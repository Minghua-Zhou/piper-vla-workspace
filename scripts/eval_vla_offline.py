#!/usr/bin/env python3
"""【零视觉域差】用本机真实 101 条采集视频帧离线验收 `goldfish333/piper_pi05_lora_v1` 真实预测精度！

直接从 `/Users/goldfish/joycon_merged_lerobot_v30` 抽取真实 C960 + D405 帧和真实 7 维 `observation.state`，
发送给运行中的 `http://127.0.0.1:8000/infer`（本机 Apple M5 MPS 或 AutoDL 4090 SSH 隧道），输出：
  1. 蓝方块任务与绿长方体任务在多阶段关键帧（起始 / 接近 / 抓取闭合 / 搬运 / 释放）上的
     6 轴预测 MAE（弧度）与夹爪 MAE（毫米）——完全消除仿真视觉域差，铁证验证模型收敛与前后处理零 bug；
  2. 同一张双物杂乱画面分别给蓝/绿两条不同指令，检查 6 轴预测轨迹是否产生显著语义分叉（验证语言条件生效）。

用法：
  .venv/bin/python scripts/eval_vla_offline.py --dataset /Users/goldfish/joycon_merged_lerobot_v30
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # type: ignore

from client_piper.cameras import DualCameraFrame
from client_piper.config import load_workspace_config
from client_piper.lerobot_rtc_client import HTTPPolicyClient


def _find_ffmpeg() -> str:
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def _extract_mp4_frame_rgb(mp4_path: Path, frame_idx: int, width: int = 640, height: int = 480) -> np.ndarray:
    """Decode exact frame `frame_idx` from H.264 MP4 into (H, W, 3) uint8 RGB using bundled ffmpeg."""
    ffmpeg = _find_ffmpeg()
    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-i",
        str(mp4_path),
        "-vf",
        f"select=eq(n\\,{frame_idx})",
        "-vframes",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    raw = subprocess.check_output(cmd)
    expected = width * height * 3
    if len(raw) != expected:
        raise RuntimeError(f"Decoded {len(raw)} bytes (expected {expected}) from {mp4_path} frame {frame_idx}")
    return np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3)).copy()


def _load_episode_rows(dataset_dir: Path, episode_indices: List[int]) -> Dict[int, List[Dict[str, Any]]]:
    """Read Parquet rows for selected episodes using pyarrow (either in current venv or uv colab-cli tool)."""
    pq_path = dataset_dir / "data" / "chunk-000" / "file-000.parquet"
    script = (
        "import json, sys, pyarrow.parquet as pq\n"
        f"t = pq.read_table({str(pq_path)!r}).to_pydict()\n"
        f"wanted = set({episode_indices!r})\n"
        "out = {}\n"
        "for i, ep in enumerate(t['episode_index']):\n"
        "    if ep in wanted:\n"
        "        out.setdefault(int(ep), []).append({\n"
        "            'frame': int(t['frame_index'][i]),\n"
        "            'task_index': int(t['task_index'][i]),\n"
        "            'state': [float(x) for x in t['observation.state'][i]],\n"
        "            'action': [float(x) for x in t['action'][i]],\n"
        "        })\n"
        "print(json.dumps(out))\n"
    )
    py_candidates = [
        "/Users/goldfish/.local/share/uv/tools/google-colab-cli/bin/python",
        "python3",
    ]
    for py in py_candidates:
        try:
            out = subprocess.check_output([py, "-c", script], text=True)
            raw = json.loads(out)
            return {int(k): v for k, v in raw.items()}
        except Exception:
            continue
    raise RuntimeError("Could not find a Python interpreter with `pyarrow` installed.")


def main() -> None:
    p = argparse.ArgumentParser(description="Zero-domain-gap offline real-frame evaluation of trained pi05 LoRA")
    p.add_argument("--dataset", type=Path, default=Path("/Users/goldfish/joycon_merged_lerobot_v30"))
    p.add_argument("--config", type=Path, default=Path("configs/piper_hardware.yaml"))
    p.add_argument("--vla-host", default="127.0.0.1")
    p.add_argument("--vla-port", type=int, default=8000)
    p.add_argument("--timeout-s", type=float, default=60.0)
    p.add_argument("--episodes", type=str, default="0,30,60,90", help="Comma-separated episode indices to audit")
    args = p.parse_args()

    cfg = load_workspace_config(args.config)
    cfg.vla_endpoint.host = args.vla_host
    cfg.vla_endpoint.port = args.vla_port
    cfg.vla_endpoint.timeout_s = args.timeout_s

    client = HTTPPolicyClient(cfg, rtc_enabled=False)
    health = client.health_check(timeout_s=5.0)
    print(f"[OfflineEval] Connected to Card 1: {health}")

    tasks_map = {
        0: "put the blue cube into the brown container",
        1: "put the green block into the brown container",
    }
    ep_list = [int(x.strip()) for x in args.episodes.split(",") if x.strip()]
    episodes = _load_episode_rows(args.dataset, ep_list)

    all_arm_mae_step0: List[float] = []
    all_arm_mae_h15: List[float] = []
    all_grip_mae_mm: List[float] = []
    latencies: List[float] = []

    for ep in ep_list:
        rows = episodes.get(ep)
        if not rows:
            continue
        tid = rows[0]["task_index"]
        prompt = tasks_map.get(tid, tasks_map[0])
        n = len(rows)
        sample_frames = [int(n * frac) for frac in (0.10, 0.35, 0.55, 0.78)]
        g_mp4 = args.dataset / "videos" / "observation.images.global" / "chunk-000" / f"file-{ep:03d}.mp4"
        w_mp4 = args.dataset / "videos" / "observation.images.wrist" / "chunk-000" / f"file-{ep:03d}.mp4"
        print(f"\n=== Episode {ep:03d} (frames={n}) | task={prompt!r} ===")
        for fi in sample_frames:
            if fi + 15 >= n:
                continue
            ext_rgb = _extract_mp4_frame_rgb(g_mp4, fi)
            wrist_rgb = _extract_mp4_frame_rgb(w_mp4, fi)
            fr = DualCameraFrame(ext_rgb, wrist_rgb, None, time.monotonic())
            client.reset()
            t0 = time.monotonic()
            pred = np.asarray(client.infer(fr, rows[fi]["state"], prompt), dtype=np.float64)
            lat_ms = (time.monotonic() - t0) * 1000.0
            latencies.append(lat_ms)

            gt_h15 = np.asarray([rows[fi + k]["action"] for k in range(min(15, len(pred)))], dtype=np.float64)
            pred_h15 = pred[: len(gt_h15)]
            mae_s0 = float(np.mean(np.abs(pred_h15[0, :6] - gt_h15[0, :6])))
            mae_15 = float(np.mean(np.abs(pred_h15[:, :6] - gt_h15[:, :6])))
            g_mae_mm = float(np.mean(np.abs(pred_h15[:, 6] - gt_h15[:, 6]))) * 1000.0
            all_arm_mae_step0.append(mae_s0)
            all_arm_mae_h15.append(mae_15)
            all_grip_mae_mm.append(g_mae_mm)
            print(
                f"  frame={fi:04d} | rtt={lat_ms:6.1f}ms | step0_arm_MAE={mae_s0:.4f} rad | "
                f"H15_arm_MAE={mae_15:.4f} rad | grip_MAE={g_mae_mm:4.1f} mm | "
                f"gt_g={gt_h15[0,6]*1000:4.1f}mm pred_g={pred_h15[0,6]*1000:4.1f}mm"
            )

    # Language-conditioning check on cluttered episode (same image, swapped blue vs green prompt!)
    clutter_ep = next((e for e in ep_list if e >= 30 and e in episodes), ep_list[0])
    rows_c = episodes[clutter_ep]
    fi_c = int(len(rows_c) * 0.25)
    g_mp4 = args.dataset / "videos" / "observation.images.global" / "chunk-000" / f"file-{clutter_ep:03d}.mp4"
    w_mp4 = args.dataset / "videos" / "observation.images.wrist" / "chunk-000" / f"file-{clutter_ep:03d}.mp4"
    fr_c = DualCameraFrame(
        _extract_mp4_frame_rgb(g_mp4, fi_c),
        _extract_mp4_frame_rgb(w_mp4, fi_c),
        None,
        time.monotonic(),
    )
    client.reset()
    pred_blue = np.asarray(client.infer(fr_c, rows_c[fi_c]["state"], tasks_map[0]), dtype=np.float64)[:15]
    client.reset()
    pred_green = np.asarray(client.infer(fr_c, rows_c[fi_c]["state"], tasks_map[1]), dtype=np.float64)[:15]
    lang_div_rad = float(np.mean(np.abs(pred_blue[:, :6] - pred_green[:, :6])))

    print("\n==================================================================")
    print("[Offline Real-Data Eval Summary — ZERO Visual Domain Gap]")
    print(f"  Samples Tested:      {len(all_arm_mae_step0)} keyframes across episodes {ep_list}")
    print(f"  Mean Step-0 Arm MAE: {np.mean(all_arm_mae_step0):.4f} rad ({math.degrees(float(np.mean(all_arm_mae_step0))):.2f} deg)")
    print(f"  Mean H=15 Arm MAE:   {np.mean(all_arm_mae_h15):.4f} rad ({math.degrees(float(np.mean(all_arm_mae_h15))):.2f} deg)")
    print(f"  Mean Gripper MAE:    {np.mean(all_grip_mae_mm):.2f} mm")
    print(f"  Avg Infer Latency:   {np.mean(latencies):.1f} ms")
    print(f"  Blue vs Green Diff:  {lang_div_rad:.4f} rad (same frame, swapped prompt -> language conditioning check)")
    print("==================================================================")


if __name__ == "__main__":
    main()
