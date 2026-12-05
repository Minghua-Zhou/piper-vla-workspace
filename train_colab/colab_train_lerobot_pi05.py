#!/usr/bin/env python3
"""Colab 5x Ultra (A100 40G/80G) 内运行的 LeRobot 原生 PyTorch π₀.₅ 微调管线。

直接使用上游成熟框架 `huggingface/lerobot`（PyTorch 一等公民）：
  1. 检测 Colab GPU 显存（自动保护防 OOM）；
  2. 安装/同步 `lerobot[pi]` 与 `peft`；
  3. 自动执行分位数统计补全（`augment_dataset_quantile_stats.py` / `recompute_stats`），
     专门修复 `stats.json` 缺少 `q01`/`q99` 导致的 `pi05` 报错；
  4. 按单卡 40G 黄金配置运行 `lerobot-train`（`lerobot/pi05_base` + PEFT LoRA + `bfloat16` + `gradient_checkpointing`）；
  5. Checkpoint 持久化至 Google Drive（防 24h 断连支持 `--resume`），训练完打包供 Mac 下载或直推 HF 私有库。
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tarfile
from pathlib import Path
from typing import List, Optional


def run_cmd(
    cmd: List[str],
    cwd: Optional[Path] = None,
    env: Optional[dict[str, str]] = None,
    dry_run: bool = False,
) -> None:
    print(f"[CMD] ({cwd or Path.cwd()}) $ {' '.join(cmd)}")
    if dry_run:
        return
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=merged_env, check=True)


def detect_gpu_vram_gb() -> float:
    if shutil.which("nvidia-smi") is None:
        return 0.0
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        return float(out.splitlines()[0].strip()) / 1024.0
    except Exception:
        return 0.0


def archive_checkpoint(output_dir: Path, export_archive: Path, dry_run: bool) -> None:
    if dry_run:
        print(f"[DryRun] Would archive {output_dir / 'checkpoints' / 'last' / 'pretrained_model'} -> {export_archive}")
        return
    target = output_dir / "checkpoints" / "last" / "pretrained_model"
    if not target.exists():
        target = output_dir
    if not target.exists():
        raise FileNotFoundError(f"Training output directory not found: {output_dir}")
    export_archive.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(export_archive, "w:gz") as tar:
        tar.add(target, arcname="pretrained_model")
    size_mb = export_archive.stat().st_size / (1024 * 1024)
    print(f"[Export] Packaged final PyTorch pi05 checkpoint: {export_archive} ({size_mb:.1f} MB)")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Colab LeRobot Native PyTorch pi05 Fine-Tuning Runner")
    p.add_argument("--dataset-repo-id", required=True, help="HF dataset repo_id (e.g. your_user/piper_vla_v2)")
    p.add_argument("--dataset-root", type=str, default="", help="Optional local dataset root inside Colab")
    p.add_argument("--pretrained-path", default="lerobot/pi05_base", help="Base PyTorch pi05 weights")
    p.add_argument("--job-name", default="piper_pi05_lora_v1")
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--save-freq", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=8, help="Per-GPU batch size (8 fits comfortably on A100 40G with LoRA)")
    p.add_argument("--use-lora", action="store_true", default=True, help="Enable Hugging Face PEFT LoRA (recommended for A100 40G)")
    p.add_argument("--full-finetune", action="store_true", help="Disable LoRA and run full fine-tuning (requires A100 80G / H100)")
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--freeze-vision-encoder", action="store_true", help="Freeze SigLIP vision encoder on very small datasets")
    p.add_argument("--n-action-steps", type=int, default=15, help="Action execution steps per chunk (15 steps = 1.0s at 15Hz)")
    p.add_argument("--skip-quantile-augment", action="store_true", help="Skip q01/q99 stats augmentation if already present")
    p.add_argument("--output-base-dir", type=Path, default=Path("/content/drive/MyDrive/piper_lerobot_pi05"))
    p.add_argument("--export-archive", type=Path, default=Path("/content/workspace/piper_pi05_final.tar.gz"))
    p.add_argument("--push-to-hub-repo", type=str, default="", help="Optional private HF repo to push trained model")
    p.add_argument("--resume", action="store_true", help="Resume from existing checkpoint in output_dir")
    p.add_argument("--dry-run", action="store_true", help="Print exact commands without executing")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    use_lora = args.use_lora and not args.full_finetune
    vram_gb = detect_gpu_vram_gb()
    print(f"[ColabEnv] GPU VRAM={vram_gb:.1f} GB | mode={'PEFT LoRA' if use_lora else 'Full FT'} | base={args.pretrained_path}")

    if not args.dry_run and not use_lora and 0 < vram_gb < 65:
        raise RuntimeError(
            f"Full fine-tuning pi05 requires ~60GB+ VRAM (detected {vram_gb:.1f}GB). "
            "Switch to A100 80G/H100 or drop --full-finetune to use PEFT LoRA."
        )

    # 1. Persistent output directory (prefer mounted Google Drive to survive 24h Colab limit)
    out_base = args.output_base_dir
    if not args.dry_run and not out_base.parent.exists():
        out_base = Path("/content/outputs")
        print(f"[Warn] Google Drive not mounted; saving outputs to {out_base}")
    output_dir = out_base / args.job_name

    # 2. Ensure upstream LeRobot (with pi05 + peft) is installed
    lerobot_dir = Path("/content/lerobot")
    if not lerobot_dir.exists():
        run_cmd(["git", "clone", "--depth", "1", "https://github.com/huggingface/lerobot.git", str(lerobot_dir)], dry_run=args.dry_run)
    run_cmd(["pip", "install", "-q", "-e", ".[pi]", "peft"], cwd=lerobot_dir, dry_run=args.dry_run)

    # 3. CRITICAL for pi05: ensure q01/q99 quantile stats exist in meta/stats.json!
    if not args.skip_quantile_augment:
        aug_script = lerobot_dir / "src" / "lerobot" / "datasets" / "v30" / "augment_dataset_quantile_stats.py"
        aug_cmd = ["python3", str(aug_script), f"--repo-id={args.dataset_repo_id}"]
        if args.dataset_root:
            aug_cmd.append(f"--root={args.dataset_root}")
        run_cmd(aug_cmd, cwd=lerobot_dir, dry_run=args.dry_run)

    # 4. Launch official `lerobot-train` for native PyTorch pi05
    train_cmd = [
        "lerobot-train",
        f"--dataset.repo_id={args.dataset_repo_id}",
        "--policy.type=pi05",
        f"--policy.pretrained_path={args.pretrained_path}",
        f"--policy.n_action_steps={args.n_action_steps}",
        f"--policy.freeze_vision_encoder={'true' if args.freeze_vision_encoder else 'false'}",
        "--policy.gradient_checkpointing=true",
        "--policy.dtype=bfloat16",
        "--policy.device=cuda",
        f"--output_dir={output_dir}",
        f"--job_name={args.job_name}",
        f"--batch_size={args.batch_size}",
        "--num_workers=4",
        f"--steps={args.steps}",
        f"--save_freq={args.save_freq}",
        "--seed=1000",
    ]
    if args.dataset_root:
        train_cmd.append(f"--dataset.root={args.dataset_root}")
    if use_lora:
        train_cmd.extend([
            "--peft.method_type=LORA",
            f"--peft.r={args.lora_r}",
            f"--peft.lora_alpha={args.lora_alpha}",
        ])
    if args.push_to_hub_repo:
        train_cmd.extend([
            "--policy.push_to_hub=true",
            f"--policy.repo_id={args.push_to_hub_repo}",
        ])
    else:
        train_cmd.append("--policy.push_to_hub=false")
    if args.resume:
        train_cmd.append("--resume=true")

    run_cmd(
        train_cmd,
        cwd=lerobot_dir,
        env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
        dry_run=args.dry_run,
    )

    # 5. Export final checkpoint tarball for Mac download
    archive_checkpoint(output_dir, args.export_archive, dry_run=args.dry_run)
    print("[ColabTrain] LeRobot native PyTorch pi05 fine-tuning pipeline completed!")


if __name__ == "__main__":
    main()
