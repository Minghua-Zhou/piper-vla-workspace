#!/usr/bin/env python3
"""纯标准库零依赖数据集健康体检脚本（可在 Mac 上直接体检真实 LeRobot v3.0 数据集）。

自动检查送入 Colab 训练 LeRobot 原生 π₀.₅ 前最致命的 6 项红线：
  1. LeRobot 版本 (v3.0)、FPS、7 维 state/action 对齐；
  2. 图像键名、分辨率、色彩通道亮度异常（如腕部相机过暗）；
  3. 动作空间类型推断（绝对值 vs 增量）与夹爪物理宽度区间；
  4. `stats.json` 是否缺少 π₀.₅ 强制要求的 `q01` / `q99` 分位数统计；
  5. 单条 Episode 时长预警（检测是否可能含大量静止/犹豫 Idle 帧）；
  6. 项目 B 所需的深度图开关与腕部 D405 内参/外参完整性。
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List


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
    passed_checks: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    blockers: List[str] = field(default_factory=list)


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
        report.passed_checks.append(f"LeRobot 格式版本正确: {version} (robot_type={info.get('robot_type')}, fps={report.fps})")
    else:
        report.warnings.append(f"数据集版本为 {version}，建议使用 LeRobot v3.0 以原生兼容 pi05")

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
                report.warnings.append(f"{req_key} 形状为 {shape}（单臂 PiPER 预期 [7]）")

    cam_keys = [k for k in features if k.startswith("observation.images.")]
    report.camera_keys = cam_keys
    if len(cam_keys) >= 2:
        report.passed_checks.append(f"检测到双视角相机特征: {cam_keys}")
    else:
        report.warnings.append(f"仅检测到 {len(cam_keys)} 路相机: {cam_keys}")

    # Check stats.json
    if not stats_path.exists():
        report.blockers.append(f"缺少 meta/stats.json: {stats_path}")
    else:
        stats: Dict[str, Any] = json.loads(stats_path.read_text(encoding="utf-8"))
        act_stats = stats.get("action", {})
        st_stats = stats.get("observation.state", {})
        has_q = ("q01" in act_stats and "q99" in act_stats and "q01" in st_stats and "q99" in st_stats)
        report.has_quantiles = has_q
        if has_q:
            report.passed_checks.append("stats.json 已包含 pi05 所需的 q01 / q99 分位数统计")
        else:
            report.blockers.append(
                "stats.json 缺少 q01 / q99 分位数统计！直接跑 lerobot-train pi05 会报 ValueError，"
                "训练前必须运行 augment_dataset_quantile_stats.py（已在 colab_train_lerobot_pi05.py 中自动集成）。"
            )

        # Infer absolute vs delta action mode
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

        # Check camera brightness anomalies
        for ck in cam_keys:
            cmean = stats.get(ck, {}).get("mean")
            if isinstance(cmean, list) and len(cmean) == 3:
                # Flatten [[[v]], [[v]], [[v]]]
                vals = []
                for ch in cmean:
                    v = ch
                    while isinstance(v, list):
                        v = v[0]
                    vals.append(float(v))
                avg_luma = sum(vals) / 3.0
                if avg_luma < 0.12:
                    report.warnings.append(
                        f"{ck} 平均亮度偏暗 (mean RGB={[round(x, 3) for x in vals]}, 约 {avg_luma*255:.0f}/255)，建议检查曝光或桌面补光"
                    )
                else:
                    report.passed_checks.append(
                        f"{ck} 亮度正常 (mean RGB={[round(x, 3) for x in vals]})"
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
                    "Joy-Con 遥操作可能包含较多静止/犹豫 Idle 帧，正式微调 pi05 前建议清洗静止帧防 Issue #912 推物不合爪"
                )
            depth_valids = sum(int(e.get("depth_valid", 0)) for e in eps)
            report.depth_enabled = depth_valids > 0
            if not report.depth_enabled:
                report.warnings.append(
                    "当前样本 depth_valid=0（未开启深度帧保存）：不影响项目 A 训练，但进入项目 B (RPent 3D Grounding) 前需打开 D405 深度流"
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

    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Audit real LeRobot v3.0 PiPER dataset before pi05 training")
    p.add_argument("dataset_path", type=Path, help="Path to dataset folder (e.g. ~/piper_testdata/piper_vla_v2_test)")
    args = p.parse_args()
    r = audit_dataset(args.dataset_path.expanduser())

    print(f"================ PiPER LeRobot v3.0 数据集体检报告 ================")
    print(f"路径: {r.dataset_root} | Episodes={r.total_episodes} | Frames={r.total_frames} | FPS={r.fps}")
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


if __name__ == "__main__":
    main()
