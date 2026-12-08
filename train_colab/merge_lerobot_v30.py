#!/usr/bin/env python3
"""Merge individual `pi05_quality/lerobot` 1-episode exports into ONE standard LeRobot v3.0 dataset.

零视频重编码（Lossless MP4 copy）+ 自动帧数/完整性门禁 + Task 文本归一化 + 全局 q01/q99 分位数重算：
  1. 扫描输入目录下所有 `*/pi05_quality/lerobot` 子目录；
  2. 自动校验每条 episode：`report.json` 存在且 `failures == []`、Parquet 行数 == `info.json` 帧数 == 双路 MP4 实测帧数、0 NaN/Inf；
     自动剔除中途传输截断或损坏的条目并明确列出；
  3. 支持 `--task-alias "old=new"` 统一历史同义指令（默认将 `put the blue cube into the container`
     归一化为 `put the blue cube into the brown container`）；
  4. 输出单个完全符合官方 `huggingface/lerobot` v3.0 规范的数据集目录，可直接上传至租用 GPU 或 Hugging Face 跑 `lerobot-train --policy.type=pi05`。
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _find_ffmpeg_binary() -> Optional[str]:
    # Prefer ffmpeg full decode (-f null -) over ffprobe header read so corrupt H.264 NAL units are caught!
    repo_root = Path(__file__).resolve().parent.parent
    candidates = list(repo_root.glob(".venv/lib/python*/site-packages/imageio_ffmpeg/binaries/ffmpeg*"))
    if candidates:
        return str(candidates[0])
    if shutil.which("ffmpeg"):
        return "ffmpeg"
    if shutil.which("ffprobe"):
        return "ffprobe"
    return None


def _count_mp4_frames_fast(mp4_path: Path, tool: Optional[str]) -> Tuple[Optional[int], Optional[str]]:
    """Decode every H.264 frame to /dev/null (~0.25s/video) to verify exact frame count and bitstream health."""
    if tool is None:
        return None, None
    try:
        if tool == "ffprobe" or Path(tool).name.startswith("ffprobe"):
            out = subprocess.check_output(
                [
                    tool,
                    "-v",
                    "error",
                    "-count_frames",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=nb_read_frames",
                    "-of",
                    "default=nokey=1:noprint_wrappers=1",
                    str(mp4_path),
                ],
                text=True,
            ).strip()
            return int(out), None
        proc = subprocess.run(
            [tool, "-nostats", "-v", "info", "-i", str(mp4_path), "-map", "0:v:0", "-f", "null", "-"],
            capture_output=True,
            text=True,
        )
        stderr = proc.stderr
        if "Invalid NAL unit" in stderr or "Decoding error" in stderr:
            # Still parse frame count for diagnostics
            fc = None
            for line in reversed(stderr.splitlines()):
                if "frame=" in line:
                    try:
                        fc = int(line.split("frame=", 1)[1].strip().split()[0])
                    except Exception:
                        pass
                    break
            return fc, "corrupt H.264 bitstream (Invalid NAL / Decoding error)"
        for line in reversed(stderr.splitlines()):
            if "frame=" in line:
                part = line.split("frame=", 1)[1].strip().split()[0]
                return int(part), None
    except Exception as exc:
        return None, str(exc)
    return None, None


def _quantile_linear(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _compute_1d_stats(vals: List[float]) -> Dict[str, Any]:
    n = len(vals)
    sv = sorted(vals)
    mean = sum(vals) / n
    var = sum((x - mean) ** 2 for x in vals) / n
    return {
        "min": [float(sv[0])],
        "max": [float(sv[-1])],
        "mean": [float(mean)],
        "std": [float(math.sqrt(max(0.0, var)))],
        "count": [int(n)],
        "q01": [_quantile_linear(sv, 0.01)],
        "q10": [_quantile_linear(sv, 0.10)],
        "q50": [_quantile_linear(sv, 0.50)],
        "q90": [_quantile_linear(sv, 0.90)],
        "q99": [_quantile_linear(sv, 0.99)],
    }


def _compute_vec_stats(rows: List[List[float]]) -> Dict[str, Any]:
    n = len(rows)
    dim = len(rows[0])
    out: Dict[str, List[float]] = {
        k: [] for k in ("min", "max", "mean", "std", "q01", "q10", "q50", "q90", "q99")
    }
    for d in range(dim):
        col = [float(r[d]) for r in rows]
        sv = sorted(col)
        mean = sum(col) / n
        var = sum((x - mean) ** 2 for x in col) / n
        out["min"].append(float(sv[0]))
        out["max"].append(float(sv[-1]))
        out["mean"].append(float(mean))
        out["std"].append(float(math.sqrt(max(0.0, var))))
        out["q01"].append(_quantile_linear(sv, 0.01))
        out["q10"].append(_quantile_linear(sv, 0.10))
        out["q50"].append(_quantile_linear(sv, 0.50))
        out["q90"].append(_quantile_linear(sv, 0.90))
        out["q99"].append(_quantile_linear(sv, 0.99))
    result: Dict[str, Any] = dict(out)
    result["count"] = [int(n)]
    return result


def _unwrap_3c(stat_3d: Any) -> List[float]:
    vals: List[float] = []
    for ch in stat_3d:
        v = ch
        while isinstance(v, list):
            v = v[0]
        vals.append(float(v))
    return vals


def _wrap_3c(vals: Sequence[float]) -> List[List[List[float]]]:
    return [[[float(v)]] for v in vals]


def _pool_video_stats(per_ep_stats: List[Tuple[int, Dict[str, Any]]]) -> Dict[str, Any]:
    """Pool per-episode image RGB stats into exact global mean/std/min/max and weighted quantiles."""
    total_n = sum(n for n, _ in per_ep_stats)
    mins = [1e9, 1e9, 1e9]
    maxs = [-1e9, -1e9, -1e9]
    means = [0.0, 0.0, 0.0]

    for n, st in per_ep_stats:
        mn = _unwrap_3c(st["min"])
        mx = _unwrap_3c(st["max"])
        mu = _unwrap_3c(st["mean"])
        for c in range(3):
            mins[c] = min(mins[c], mn[c])
            maxs[c] = max(maxs[c], mx[c])
            means[c] += (n / total_n) * mu[c]

    stds = [0.0, 0.0, 0.0]
    for n, st in per_ep_stats:
        mu = _unwrap_3c(st["mean"])
        sd = _unwrap_3c(st["std"])
        for c in range(3):
            stds[c] += (n / total_n) * (sd[c] ** 2 + (mu[c] - means[c]) ** 2)
    stds = [math.sqrt(max(0.0, v)) for v in stds]

    pooled: Dict[str, Any] = {
        "min": _wrap_3c(mins),
        "max": _wrap_3c(maxs),
        "mean": _wrap_3c(means),
        "std": _wrap_3c(stds),
    }
    for qk in ("q01", "q10", "q50", "q90", "q99"):
        if all(qk in st for _, st in per_ep_stats):
            qv = [0.0, 0.0, 0.0]
            for n, st in per_ep_stats:
                vals = _unwrap_3c(st[qk])
                for c in range(3):
                    qv[c] += (n / total_n) * vals[c]
            pooled[qk] = _wrap_3c(qv)
    pooled["count"] = [int(total_n)]
    return pooled


def merge_joycon_sessions(
    input_root: Path,
    output_dir: Path,
    task_aliases: Dict[str, str],
    verify_videos: bool = True,
    overwrite: bool = False,
) -> Dict[str, Any]:
    import pyarrow as pa  # type: ignore
    import pyarrow.parquet as pq  # type: ignore

    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(f"Output dir already exists: {output_dir} (pass --overwrite)")
        shutil.rmtree(output_dir)

    tool = _find_ffmpeg_binary() if verify_videos else None
    session_dirs = sorted(
        d
        for d in input_root.iterdir()
        if d.is_dir() and (d / "pi05_quality" / "lerobot" / "meta" / "info.json").exists()
    )
    if not session_dirs:
        raise RuntimeError(f"No `*/pi05_quality/lerobot` exports found under {input_root}")

    valid_eps: List[Tuple[Path, str, int, Dict[str, Any]]] = []
    skipped: List[Tuple[str, str]] = []

    for d in session_dirs:
        pq_dir = d / "pi05_quality"
        lr_dir = pq_dir / "lerobot"
        rep_path = pq_dir / "report.json"
        if not rep_path.exists():
            skipped.append((d.name, "missing report.json (incomplete export/copy)"))
            continue
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        if rep.get("failures"):
            skipped.append((d.name, f"report failures={rep['failures']}"))
            continue

        info = json.loads((lr_dir / "meta" / "info.json").read_text(encoding="utf-8"))
        nf = int(info["total_frames"])
        data_pf = lr_dir / "data" / "chunk-000" / "file-000.parquet"
        g_mp4 = lr_dir / "videos" / "observation.images.global" / "chunk-000" / "file-000.mp4"
        w_mp4 = lr_dir / "videos" / "observation.images.wrist" / "chunk-000" / "file-000.mp4"
        if not (data_pf.exists() and g_mp4.exists() and w_mp4.exists()):
            skipped.append((d.name, "missing parquet or mp4"))
            continue

        tbl = pq.read_table(data_pf)
        if tbl.num_rows != nf:
            skipped.append((d.name, f"parquet rows {tbl.num_rows} != info total_frames {nf}"))
            continue
        # NaN/Inf check
        st_rows = tbl["observation.state"].to_pylist()
        ac_rows = tbl["action"].to_pylist()
        if any(not math.isfinite(float(x)) for r in st_rows for x in r) or any(
            not math.isfinite(float(x)) for r in ac_rows for x in r
        ):
            skipped.append((d.name, "NaN or Inf detected in state/action"))
            continue

        if verify_videos and tool is not None:
            gc, gerr = _count_mp4_frames_fast(g_mp4, tool)
            wc, werr = _count_mp4_frames_fast(w_mp4, tool)
            if gerr or werr:
                skipped.append((d.name, f"MP4 decode error: global=({gc}, {gerr}), wrist=({wc}, {werr})"))
                continue
            if (gc is not None and gc != nf) or (wc is not None and wc != nf):
                skipped.append((d.name, f"MP4 frame mismatch: info={nf}, global={gc}, wrist={wc}"))
                continue

        raw_task = str(rep.get("task", "")).strip()
        norm_task = task_aliases.get(raw_task, raw_task)
        valid_eps.append((d, norm_task, nf, info))

    if not valid_eps:
        raise RuntimeError(f"Zero valid episodes passed integrity checks! Skipped: {skipped}")

    # Build deterministic task vocabulary sorted by first appearance
    task_to_idx: Dict[str, int] = {}
    for _, t, _, _ in valid_eps:
        if t not in task_to_idx:
            task_to_idx[t] = len(task_to_idx)

    # Create standard LeRobot v3.0 directory tree
    (output_dir / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (output_dir / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (output_dir / "videos" / "observation.images.global" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (output_dir / "videos" / "observation.images.wrist" / "chunk-000").mkdir(parents=True, exist_ok=True)

    data_tables = []
    ep_tables = []
    global_vid_stats: List[Tuple[int, Dict[str, Any]]] = []
    wrist_vid_stats: List[Tuple[int, Dict[str, Any]]] = []
    offset = 0
    template_info: Dict[str, Any] = {}
    template_tasks_meta = None
    manifest_rows = []

    for ep_idx, (sess_dir, norm_task, nf, info) in enumerate(valid_eps):
        lr_dir = sess_dir / "pi05_quality" / "lerobot"
        t_idx = task_to_idx[norm_task]
        if ep_idx == 0:
            template_info = json.loads(json.dumps(info))
            template_tasks_meta = pq.read_table(lr_dir / "meta" / "tasks.parquet").schema.metadata

        # 1. Lossless copy both MP4 files as chunk-000/file-{ep_idx:03d}.mp4
        for cam_key in ("observation.images.global", "observation.images.wrist"):
            src_mp4 = lr_dir / "videos" / cam_key / "chunk-000" / "file-000.mp4"
            dst_mp4 = output_dir / "videos" / cam_key / "chunk-000" / f"file-{ep_idx:03d}.mp4"
            shutil.copy2(src_mp4, dst_mp4)

        # 2. Rewrite data parquet indices
        dtbl = pq.read_table(lr_dir / "data" / "chunk-000" / "file-000.parquet")
        ep_col = pa.array([ep_idx] * nf, type=pa.int64())
        idx_col = pa.array(list(range(offset, offset + nf)), type=pa.int64())
        tsk_col = pa.array([t_idx] * nf, type=pa.int64())
        dtbl = dtbl.set_column(dtbl.schema.get_field_index("episode_index"), "episode_index", ep_col)
        dtbl = dtbl.set_column(dtbl.schema.get_field_index("index"), "index", idx_col)
        dtbl = dtbl.set_column(dtbl.schema.get_field_index("task_index"), "task_index", tsk_col)
        data_tables.append(dtbl)

        # 3. Rewrite episodes metadata row
        etbl = pq.read_table(lr_dir / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
        idx_stats = _compute_1d_stats([float(i) for i in range(offset, offset + nf)])
        ep_stats = _compute_1d_stats([float(ep_idx)] * nf)
        tk_stats = _compute_1d_stats([float(t_idx)] * nf)

        updates: Dict[str, Any] = {
            "episode_index": [ep_idx],
            "tasks": [[norm_task]],
            "data/chunk_index": [0],
            "data/file_index": [0],
            "videos/observation.images.global/chunk_index": [0],
            "videos/observation.images.global/file_index": [ep_idx],
            "videos/observation.images.wrist/chunk_index": [0],
            "videos/observation.images.wrist/file_index": [ep_idx],
            "meta/episodes/chunk_index": [0],
            "meta/episodes/file_index": [0],
            "dataset_from_index": [offset],
            "dataset_to_index": [offset + nf],
        }
        for prefix, st_dict in [
            ("stats/index", idx_stats),
            ("stats/episode_index", ep_stats),
            ("stats/task_index", tk_stats),
        ]:
            for sk, sv in st_dict.items():
                col_name = f"{prefix}/{sk}"
                if col_name in etbl.column_names:
                    updates[col_name] = [sv]

        for col_name, py_val in updates.items():
            ci = etbl.schema.get_field_index(col_name)
            if ci >= 0:
                field = etbl.schema.field(ci)
                etbl = etbl.set_column(ci, field, pa.array(py_val, type=field.type))
        ep_tables.append(etbl)

        # 4. Collect per-episode image stats for exact global pooling
        ep_stats_json = json.loads((lr_dir / "meta" / "stats.json").read_text(encoding="utf-8"))
        global_vid_stats.append((nf, ep_stats_json["observation.images.global"]))
        wrist_vid_stats.append((nf, ep_stats_json["observation.images.wrist"]))

        manifest_rows.append(
            {
                "episode_index": ep_idx,
                "source_session": sess_dir.name,
                "task": norm_task,
                "task_index": t_idx,
                "frames": nf,
                "dataset_from_index": offset,
                "dataset_to_index": offset + nf,
            }
        )
        offset += nf

    # Write merged data parquet
    merged_data = pa.concat_tables(data_tables)
    pq.write_table(merged_data, output_dir / "data" / "chunk-000" / "file-000.parquet")

    # Write merged episodes metadata parquet
    merged_eps = pa.concat_tables(ep_tables)
    pq.write_table(merged_eps, output_dir / "meta" / "episodes" / "chunk-000" / "file-000.parquet")

    # Write meta/tasks.parquet preserving pandas index metadata
    tasks_ordered = [t for t, _ in sorted(task_to_idx.items(), key=lambda kv: kv[1])]
    tasks_schema = pa.schema(
        [
            pa.field("task_index", pa.int64()),
            pa.field("__index_level_0__", pa.large_string()),
        ],
        metadata=template_tasks_meta,
    )
    tasks_tbl = pa.table(
        {
            "task_index": pa.array(list(range(len(tasks_ordered))), type=pa.int64()),
            "__index_level_0__": pa.array(tasks_ordered, type=pa.large_string()),
        },
        schema=tasks_schema,
    )
    pq.write_table(tasks_tbl, output_dir / "meta" / "tasks.parquet")

    # Compute exact global meta/stats.json across ALL frames (including q01..q99!)
    global_stats: Dict[str, Any] = {}
    for vec_col in ("observation.state", "action", "observation.joint_velocity", "observation.ee_pose"):
        if vec_col in merged_data.column_names:
            global_stats[vec_col] = _compute_vec_stats(merged_data[vec_col].to_pylist())
    for scalar_col in ("timestamp", "frame_index", "episode_index", "index", "task_index"):
        if scalar_col in merged_data.column_names:
            global_stats[scalar_col] = _compute_1d_stats(
                [float(x) for x in merged_data[scalar_col].to_pylist()]
            )
    global_stats["observation.images.global"] = _pool_video_stats(global_vid_stats)
    global_stats["observation.images.wrist"] = _pool_video_stats(wrist_vid_stats)
    (output_dir / "meta" / "stats.json").write_text(
        json.dumps(global_stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Write meta/info.json
    template_info["total_episodes"] = len(valid_eps)
    template_info["total_frames"] = offset
    template_info["total_tasks"] = len(tasks_ordered)
    template_info["splits"] = {"train": f"0:{len(valid_eps)}"}
    (output_dir / "meta" / "info.json").write_text(
        json.dumps(template_info, indent=4, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Copy latest D405 calibration file alongside dataset for Project B reference
    calib_files = sorted(input_root.glob("*/pi05_quality/depth/calibration/*.json"))
    if calib_files:
        calib_dst = output_dir / "calibration"
        calib_dst.mkdir(exist_ok=True)
        shutil.copy2(calib_files[-1], calib_dst / "d405_calibration.json")

    summary = {
        "input_root": str(input_root),
        "output_dir": str(output_dir),
        "total_episodes": len(valid_eps),
        "total_frames": offset,
        "tasks": {t: sum(1 for r in manifest_rows if r["task"] == t) for t in tasks_ordered},
        "skipped": skipped,
    }
    (output_dir / "merge_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Merge 1-episode pi05_quality exports into one LeRobot v3.0 dataset")
    p.add_argument("--input-root", type=Path, required=True, help="Root folder containing session dirs (e.g. ~/joycon)")
    p.add_argument("--output-dir", type=Path, required=True, help="Output merged LeRobot v3.0 dataset directory")
    p.add_argument(
        "--task-alias",
        action="append",
        default=["put the blue cube into the container=put the blue cube into the brown container"],
        help="Rewrite task strings as 'old=new' (repeatable)",
    )
    p.add_argument("--no-verify-videos", action="store_true", help="Skip MP4 frame count scan")
    p.add_argument("--overwrite", action="store_true", help="Overwrite output directory if it exists")
    args = p.parse_args()

    aliases: Dict[str, str] = {}
    for item in args.task_alias:
        if "=" in item:
            old, new = item.split("=", 1)
            aliases[old.strip()] = new.strip()

    summary = merge_joycon_sessions(
        input_root=args.input_root.expanduser(),
        output_dir=args.output_dir.expanduser(),
        task_aliases=aliases,
        verify_videos=not args.no_verify_videos,
        overwrite=args.overwrite,
    )
    print("================ LeRobot v3.0 合并完成 ================")
    print(f"输出目录: {summary['output_dir']}")
    print(f"有效 Episodes: {summary['total_episodes']} | 总帧数: {summary['total_frames']}")
    print(f"Task 分布: {summary['tasks']}")
    if summary["skipped"]:
        print(f"自动剔除异常/截断目录 ({len(summary['skipped'])} 个):")
        for name, reason in summary["skipped"]:
            print(f"  - {name}: {reason}")


if __name__ == "__main__":
    main()
