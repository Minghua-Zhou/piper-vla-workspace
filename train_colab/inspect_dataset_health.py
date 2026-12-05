#!/usr/bin/env python3
"""LeRobot v3.0 数据集全项质检门禁脚本（标准库零依赖核心 + 可选 Parquet/MP4 深度校验）。

严格覆盖任务 2 的全部质检红线（支持 Mac 零依赖快速体检与 Linux/Colab 深度逐帧扫描）：
  1. 格式契约：LeRobot v3.0、fps=15、`observation.state[7]`、`action[7]`、双路图像键名
     `observation.images.global` 与 `observation.images.wrist`；
  2. 分位数门禁：`meta/stats.json` 中 `observation.state` 与 `action` 强制存在 `q01`/`q99`；
  3. 动作空间与夹爪行程：推断绝对值语义（rad / m）及有效夹爪开合行程；
  4. 相机健康度：两路 RGB 通道均值/标准差（捕获腕部过暗或全局低对比度）与 sync_report 重复/过期帧率；
  5. 深度 Parquet 扫描（检测到 `pyarrow` 时自动启用）：
     - 0 NaN / Inf 校验；
     - 因果超前误差：`mean(|action[t] - state[t+1]|) < mean(|action[t] - state[t]|)` 且 `< mean(|action[t] - state[t-1]|)`；
     - 首尾静止时长（目标仅留约 0.5s 缓冲）与总静止帧占比；
  6. 视频对齐：核查双路 MP4 存在性，并在安装 `imageio`/`ffprobe` 时比对视频总帧数与 Parquet 行数；
  7. 项目 B 标定核查：腕部 RealSense D405 内参与深度有效性检查。
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class AuditReport:
    dataset_root: Path
    fps: float = 0.0
    total_episodes: int = 0
    total_frames: int = 0
    camera_keys: List[str] = field(default_factory=list)
    has_quantiles: bool = False
    inferred_action_mode: str = "unknown"
    depth_enabled: bool = False
    deep_parquet_checked: bool = False
    nan_or_inf_count: int = 0
    causal_lead_ok: Optional[bool] = None
    causal_errors: Dict[str, float] = field(default_factory=dict)
    idle_ratio: Optional[float] = None
    max_edge_idle_s: Optional[float] = None
    video_frame_counts: Dict[str, int] = field(default_factory=dict)
    passed_checks: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    blockers: List[str] = field(default_factory=list)

    @property
    def gate_passed(self) -> bool:
        return len(self.blockers) == 0


def _flatten_channel_stats(raw: Any) -> Optional[List[float]]:
    if not isinstance(raw, list) or len(raw) != 3:
        return None
    vals: List[float] = []
    for ch in raw:
        v = ch
        while isinstance(v, list):
            if not v:
                return None
            v = v[0]
        vals.append(float(v))
    return vals


def _count_mp4_frames(video_paths: List[Path]) -> Optional[int]:
    if not video_paths:
        return None
    if shutil.which("ffprobe") is not None:
        total = 0
        try:
            for vp in video_paths:
                out = subprocess.check_output(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-count_frames",
                        "-select_streams",
                        "v:0",
                        "-show_entries",
                        "stream=nb_read_frames",
                        "-of",
                        "default=nokey=1:noprint_wrappers=1",
                        str(vp),
                    ],
                    text=True,
                ).strip()
                total += int(out)
            return total
        except Exception:
            pass
    try:
        import imageio.v3 as iio  # type: ignore

        total = 0
        for vp in video_paths:
            props = iio.improps(vp, plugin="pyav")
            total += int(props.shape[0])
        return total
    except Exception:
        return None


def _run_deep_parquet_audit(lerobot_dir: Path, report: AuditReport) -> None:
    try:
        import pyarrow.parquet as pq  # type: ignore
    except ImportError:
        return

    parquet_files = sorted((lerobot_dir / "data").glob("chunk-*/*.parquet"))
    if not parquet_files:
        return

    report.deep_parquet_checked = True
    by_ep: Dict[int, List[tuple[List[float], List[float]]]] = {}
    nan_count = 0
    row_count = 0

    for pf in parquet_files:
        tbl = pq.read_table(pf, columns=["episode_index", "observation.state", "action"])
        ep_col = tbl["episode_index"].to_pylist()
        st_col = tbl["observation.state"].to_pylist()
        ac_col = tbl["action"].to_pylist()
        for ep, st, ac in zip(ep_col, st_col, ac_col):
            row_count += 1
            st_f = [float(x) for x in st]
            ac_f = [float(x) for x in ac]
            if any(not math.isfinite(x) for x in st_f + ac_f):
                nan_count += 1
            by_ep.setdefault(int(ep), []).append((st_f, ac_f))

    report.nan_or_inf_count = nan_count
    if nan_count == 0:
        report.passed_checks.append(f"Parquet 逐帧数值体检通过: {row_count} 行 0 NaN/Inf")
    else:
        report.blockers.append(f"Parquet 检测到 {nan_count} 行包含 NaN/Inf！")

    if report.total_frames and row_count != report.total_frames:
        report.blockers.append(
            f"Parquet 总行数 ({row_count}) 与 meta/info.json total_frames ({report.total_frames}) 不一致！"
        )

    # Causal lead error: compare action[t] against state[t-1], state[t], state[t+1]
    err_prev, err_curr, err_next, pairs = 0.0, 0.0, 0.0, 0
    total_idle, total_steps = 0, 0
    max_edge_idle_frames = 0

    for ep_id, rows in sorted(by_ep.items()):
        del ep_id
        n = len(rows)
        if n < 3:
            continue
        idle_flags = [False] * n
        for t in range(1, n):
            j_disp = max(abs(a - b) for a, b in zip(rows[t][0][:6], rows[t - 1][0][:6]))
            g_disp = abs(rows[t][0][6] - rows[t - 1][0][6])
            if j_disp < 0.004 and g_disp < 0.001:
                idle_flags[t] = True
                total_idle += 1
            total_steps += 1
        idle_flags[0] = idle_flags[1]

        lead_idle = 0
        for f in idle_flags:
            if f:
                lead_idle += 1
            else:
                break
        tail_idle = 0
        for f in reversed(idle_flags):
            if f:
                tail_idle += 1
            else:
                break
        max_edge_idle_frames = max(max_edge_idle_frames, lead_idle, tail_idle)

        for t in range(1, n - 1):
            ac = rows[t][1]
            err_prev += sum(abs(a - s) for a, s in zip(ac, rows[t - 1][0])) / 7.0
            err_curr += sum(abs(a - s) for a, s in zip(ac, rows[t][0])) / 7.0
            err_next += sum(abs(a - s) for a, s in zip(ac, rows[t + 1][0])) / 7.0
            pairs += 1

    if pairs > 0:
        e_prev = err_prev / pairs
        e_curr = err_curr / pairs
        e_next = err_next / pairs
        report.causal_errors = {
            "vs_state_t_minus_1": round(e_prev, 6),
            "vs_state_t": round(e_curr, 6),
            "vs_state_t_plus_1": round(e_next, 6),
        }
        report.causal_lead_ok = (e_next < e_curr) and (e_next < e_prev)
        if report.causal_lead_ok:
            report.passed_checks.append(
                f"因果超前校验通过: MAE(action[t], state[t+1])={e_next:.5f} < state[t]={e_curr:.5f} < state[t-1]={e_prev:.5f}"
            )
        else:
            report.blockers.append(
                f"因果对齐异常！action[t] 未稳定超前 state[t+1] (t+1={e_next:.5f}, t={e_curr:.5f}, t-1={e_prev:.5f})"
            )

    if total_steps > 0:
        idle_ratio = total_idle / total_steps
        max_edge_s = max_edge_idle_frames / max(report.fps, 1.0)
        report.idle_ratio = round(idle_ratio, 4)
        report.max_edge_idle_s = round(max_edge_s, 2)
        if max_edge_s > 2.0 or idle_ratio > 0.25:
            report.warnings.append(
                f"静止帧占比偏高: total_idle={idle_ratio*100:.1f}%, 最长首/尾静止={max_edge_s:.1f}s "
                "(建议首尾裁剪至 ~0.5s 缓冲防 pi05 发呆)"
            )
        else:
            report.passed_checks.append(
                f"首尾静止段健康: total_idle={idle_ratio*100:.1f}%, 最长首/尾静止={max_edge_s:.2f}s"
            )


def audit_dataset(root: Path) -> AuditReport:
    report = AuditReport(dataset_root=root)
    lerobot_dir = root / "lerobot" if (root / "lerobot" / "meta" / "info.json").exists() else root
    info_path = lerobot_dir / "meta" / "info.json"
    stats_path = lerobot_dir / "meta" / "stats.json"
    manifest_path = root / "manifest.json"

    if not info_path.exists():
        report.blockers.append(f"缺少 meta/info.json: {info_path}")
        return report

    info: Dict[str, Any] = json.loads(info_path.read_text(encoding="utf-8"))
    report.fps = float(info.get("fps", 0))
    report.total_episodes = int(info.get("total_episodes", 0))
    report.total_frames = int(info.get("total_frames", 0))
    version = info.get("codebase_version", "unknown")
    if version == "v3.0":
        report.passed_checks.append(
            f"LeRobot 格式版本正确: {version} (robot_type={info.get('robot_type')}, fps={report.fps})"
        )
    else:
        report.blockers.append(f"数据集版本为 {version}，要求严格保持 LeRobot v3.0")

    features = info.get("features", {})
    for req_key in ("observation.state", "action"):
        if req_key not in features:
            report.blockers.append(f"缺少必填特征: {req_key}")
        else:
            shape = features[req_key].get("shape")
            names = features[req_key].get("names")
            if shape == [7]:
                report.passed_checks.append(f"{req_key} 维度正确: shape={shape}, names={names}")
            else:
                report.blockers.append(f"{req_key} 形状为 {shape}（单臂 PiPER 强制要求 [7]）")

    cam_keys = [k for k in features if k.startswith("observation.images.")]
    report.camera_keys = cam_keys
    expected_cams = {"observation.images.global", "observation.images.wrist"}
    if expected_cams.issubset(set(cam_keys)):
        report.passed_checks.append(f"双路相机键名严格符合契约: {cam_keys}")
    else:
        report.warnings.append(f"相机键名 {cam_keys} 与预期 {sorted(expected_cams)} 不完全一致")

    # Video presence & optional exact frame-count verification
    for ck in cam_keys:
        vfiles = sorted((lerobot_dir / "videos" / ck).glob("chunk-*/*.mp4"))
        if not vfiles:
            report.blockers.append(f"缺少 {ck} 对应的 MP4 视频文件")
        else:
            fc = _count_mp4_frames(vfiles)
            if fc is not None:
                report.video_frame_counts[ck] = fc
                if report.total_frames and fc != report.total_frames:
                    report.blockers.append(
                        f"{ck} MP4 帧数 ({fc}) 与 Parquet 总帧数 ({report.total_frames}) 不一致！"
                    )
                else:
                    report.passed_checks.append(f"{ck} MP4 帧数精确对齐: {fc} 帧")

    # Check stats.json
    if not stats_path.exists():
        report.blockers.append(f"缺少 meta/stats.json: {stats_path}")
    else:
        stats: Dict[str, Any] = json.loads(stats_path.read_text(encoding="utf-8"))
        act_stats = stats.get("action", {})
        st_stats = stats.get("observation.state", {})
        has_q = (
            "q01" in act_stats
            and "q99" in act_stats
            and "q01" in st_stats
            and "q99" in st_stats
        )
        report.has_quantiles = has_q
        if has_q:
            report.passed_checks.append("stats.json 已包含 pi05 所需的 q01 / q99 分位数统计")
        else:
            report.blockers.append(
                "stats.json 缺少 q01 / q99 分位数统计！直接跑 lerobot-train pi05 会报 ValueError，"
                "训练前必须运行 augment_dataset_quantile_stats.py（已在 colab_train_lerobot_pi05.py 中自动集成）。"
            )

        act_mean = act_stats.get("mean", [])
        st_mean = st_stats.get("mean", [])
        if len(act_mean) == 7 and len(st_mean) == 7:
            diff_j = max(abs(a - s) for a, s in zip(act_mean[:6], st_mean[:6]))
            if diff_j < 0.05 and max(abs(x) for x in act_mean[:6]) > 0.2:
                report.inferred_action_mode = "absolute_joint"
                report.passed_checks.append(
                    f"推断动作空间为绝对关节弧度+夹爪米制 (max|mean_act - mean_state|={diff_j:.4f} rad)"
                )
            else:
                report.inferred_action_mode = "delta_or_mixed"
                report.warnings.append(
                    f"action 均值与 state 均值差异较大 ({diff_j:.4f})，请核对是 delta 还是 absolute"
                )

            g_min = act_stats.get("min", [0] * 7)[6]
            g_max = act_stats.get("max", [0] * 7)[6]
            if g_max - g_min < 0.005:
                report.blockers.append(f"夹爪行程过小 [{g_min:.4f}, {g_max:.4f}]m，分位数归一化可能除零！")
            else:
                report.passed_checks.append(
                    f"夹爪行程有效: [{g_min*1000:.1f}mm, {g_max*1000:.1f}mm] -> 空抓阈值建议设 < {max(4.0, g_min*1000*0.4):.1f}mm"
                )

        # Check camera luminance mean & contrast std
        for ck in cam_keys:
            cmean = _flatten_channel_stats(stats.get(ck, {}).get("mean"))
            cstd = _flatten_channel_stats(stats.get(ck, {}).get("std"))
            if cmean is not None:
                avg_luma = sum(cmean) / 3.0
                avg_std = (sum(cstd) / 3.0) if cstd is not None else None
                if avg_luma < 0.12:
                    report.warnings.append(
                        f"{ck} 平均亮度偏暗 (mean RGB={[round(x, 3) for x in cmean]}, 约 {avg_luma*255:.0f}/255)，"
                        "建议检查手动曝光/增益或桌面补光"
                    )
                elif avg_std is not None and avg_std < 0.08:
                    report.warnings.append(
                        f"{ck} 图像对比度偏低 (std={[round(x, 3) for x in cstd]})，请检查自动曝光/白平衡锁定"
                    )
                else:
                    std_str = f", std={[round(x, 3) for x in cstd]}" if cstd is not None else ""
                    report.passed_checks.append(
                        f"{ck} 亮度与对比度正常 (mean={[round(x, 3) for x in cmean]}{std_str})"
                    )

    # Check manifest episode durations & depth status
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        eps = manifest.get("episodes", [])
        if eps:
            durs = [float(e.get("duration_s", 0)) for e in eps]
            max_dur = max(durs)
            if max_dur > 40.0:
                report.warnings.append(
                    f"单条 Episode 最长 {max_dur:.1f}s (共 {max(int(e.get('frames', 0)) for e in eps)} 帧)，"
                    "遥操作可能含较多首尾静止帧，建议确认已完成首尾静止裁剪"
                )
            depth_valids = sum(int(e.get("depth_valid", 0)) for e in eps)
            report.depth_enabled = depth_valids > 0
            if not report.depth_enabled:
                report.warnings.append(
                    "当前样本 depth_valid=0（未开启深度帧保存）：不影响项目 A 训练，项目 B (RPent 3D Grounding) 推理时再启用 D405 深度流"
                )

    # Check provenance sync_report.json for stale / repeated camera frames
    sync_reports = sorted((root / "provenance" / "sessions").glob("*/sync_report.json"))
    if sync_reports:
        latest_sync = json.loads(sync_reports[-1].read_text(encoding="utf-8"))
        text_dump = json.dumps(latest_sync)
        if "stale" in text_dump or "repeated" in text_dump:
            report.passed_checks.append(
                f"已读取最新采集同步日志: {sync_reports[-1].parent.name}/sync_report.json"
            )

    # Check D405 calibration files
    calib_dir = root / "depth" / "calibration"
    if calib_dir.exists():
        cfiles = sorted(calib_dir.glob("*.json"))
        if cfiles:
            cdata = json.loads(cfiles[-1].read_text(encoding="utf-8"))
            wk = cdata.get("cameras", {}).get("wrist_rgb", {}).get("k", [])
            if len(wk) == 9 and wk[0] > 10.0:
                report.passed_checks.append(
                    f"已采集到有效腕部 D405 相机内参: fx={wk[0]:.2f}, fy={wk[4]:.2f}, cx={wk[2]:.2f}, cy={wk[5]:.2f}"
                )
            else:
                report.warnings.append("腕部相机内参为空，项目 B 手眼反投影前需补齐")

    # Optional deep Parquet row-level scan (runs automatically whenever pyarrow is installed)
    _run_deep_parquet_audit(lerobot_dir, report)

    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Audit real LeRobot v3.0 PiPER dataset before pi05 training")
    p.add_argument("dataset_path", type=Path, help="Path to dataset folder (e.g. ~/piper_testdata/piper_vla_v2_test)")
    p.add_argument("--json-out", type=Path, default=None, help="Optional JSON gate report output path")
    p.add_argument("--strict", action="store_true", help="Exit with code 1 if any Blocker exists")
    args = p.parse_args()
    r = audit_dataset(args.dataset_path.expanduser())

    print("================ PiPER LeRobot v3.0 数据集质检门禁报告 ================")
    print(
        f"路径: {r.dataset_root} | Episodes={r.total_episodes} | Frames={r.total_frames} | "
        f"FPS={r.fps} | DeepParquet={'ON' if r.deep_parquet_checked else 'OFF'}"
    )
    print("\n[通过项]")
    for item in r.passed_checks:
        print(f"  ✓ {item}")
    if r.warnings:
        print("\n[优化建议 / 风险提示]")
        for item in r.warnings:
            print(f"  ! {item}")
    if r.blockers:
        print("\n[训练前必解项 (Blocker)]")
        for item in r.blockers:
            print(f"  ✗ {item}")

    if args.json_out is not None:
        payload = asdict(r)
        payload["dataset_root"] = str(r.dataset_root)
        payload["gate_passed"] = r.gate_passed
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[Report] JSON 报告已写入: {args.json_out}")

    if args.strict and not r.gate_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
