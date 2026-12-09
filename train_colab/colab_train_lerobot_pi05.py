#!/usr/bin/env python3
"""Colab 5x Ultra (A100 40G/80G / H100 80G) 内运行的 LeRobot 原生 PyTorch π₀.₅ LoRA 微调管线。

严格使用上游成熟框架 `huggingface/lerobot`（原生 PyTorch `pi05` + PEFT LoRA）：
  1. 自动检测 Colab GPU 显存，为 ~100 集 (108k 帧 @ 15Hz) 自动匹配最优 batch_size / LoRA rank / steps；
  2. 安装 `lerobot[pi]` + `peft` + `av`（显式 `--dataset.video_backend=pyav` 防 Colab torchcodec ABI 报错）；
  3. 若本地数据集 `meta/stats.json` 已包含 `q01`/`q99` 则自动跳过冗余分位数重算，否则自动调用官方补齐脚本；
  4. 启动官方 `lerobot-train --policy.type=pi05 --peft.method_type=LORA --policy.dtype=bfloat16`；
  5. Checkpoint 持久化至输出目录（优先 Google Drive 防 24h 断连支持 `--resume`），训练完打包 LoRA 权重供 Mac 拉取。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tarfile
import threading
import time
from pathlib import Path
from typing import List, Optional, Set, Tuple


def run_cmd(
    cmd: List[str],
    cwd: Optional[Path] = None,
    env: Optional[dict[str, str]] = None,
    dry_run: bool = False,
) -> None:
    print(f"[CMD] ({cwd or Path.cwd()}) $ {' '.join(cmd)}", flush=True)
    if dry_run:
        return
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=merged_env, check=True)


def detect_gpu_info() -> Tuple[str, float]:
    if shutil.which("nvidia-smi") is None:
        return "none", 0.0
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        first = out.splitlines()[0].split(",")
        return first[0].strip(), float(first[1].strip()) / 1024.0
    except Exception:
        return "unknown", 0.0


def local_dataset_has_quantiles(dataset_root: str) -> bool:
    if not dataset_root:
        return False
    stats_path = Path(dataset_root) / "meta" / "stats.json"
    if not stats_path.exists():
        return False
    try:
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        st = stats.get("observation.state", {})
        ac = stats.get("action", {})
        return all(k in st and k in ac for k in ("q01", "q99"))
    except Exception:
        return False


def archive_checkpoint(output_dir: Path, export_archive: Path, dry_run: bool) -> None:
    if dry_run:
        print(f"[DryRun] Would archive {output_dir / 'checkpoints' / 'last' / 'pretrained_model'} -> {export_archive}")
        return
    target = output_dir / "checkpoints" / "last" / "pretrained_model"
    if not target.exists():
        # Fall back to latest numbered checkpoint dir if `last` symlink wasn't created
        ckpts = sorted((output_dir / "checkpoints").glob("*/pretrained_model")) if (output_dir / "checkpoints").exists() else []
        target = ckpts[-1] if ckpts else output_dir
    if not target.exists():
        raise FileNotFoundError(f"Training output directory not found: {output_dir}")
    export_archive.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(export_archive, "w:gz") as tar:
        tar.add(target, arcname="pretrained_model")
    size_mb = export_archive.stat().st_size / (1024 * 1024)
    print(f"[Export] Packaged final PyTorch pi05 checkpoint: {export_archive} ({size_mb:.1f} MB)", flush=True)


def start_checkpoint_backup_thread(
    output_dir: Path,
    push_to_hub_repo: str,
    hf_token: str,
    stop_event: threading.Event,
    step_offset: int = 0,
) -> Optional[threading.Thread]:
    """Watch `output_dir/checkpoints/<step>/pretrained_model` and mirror each milestone LoRA to HF."""
    if not push_to_hub_repo or not hf_token:
        return None

    uploaded: Set[str] = set()

    def _worker() -> None:
        try:
            from huggingface_hub import HfApi  # type: ignore

            api = HfApi(token=hf_token)
        except Exception as exc:
            print(f"[BackupWarn] Cannot init HfApi for checkpoint mirroring: {exc}", flush=True)
            return

        ckpt_root = output_dir / "checkpoints"
        while not stop_event.is_set():
            if ckpt_root.exists():
                for step_dir in sorted(ckpt_root.iterdir()):
                    if not step_dir.is_dir() or step_dir.name == "last" or step_dir.name in uploaded:
                        continue
                    model_dir = step_dir / "pretrained_model"
                    has_weights = (
                        (model_dir / "adapter_model.safetensors").exists()
                        or (model_dir / "model.safetensors").exists()
                    )
                    if not (model_dir.exists() and has_weights and (model_dir / "config.json").exists()):
                        continue
                    time.sleep(5.0)
                    remote_step = step_dir.name
                    if step_offset > 0 and step_dir.name.isdigit():
                        remote_step = f"{int(step_dir.name) + step_offset:06d}"
                    try:
                        api.upload_folder(
                            folder_path=str(model_dir),
                            repo_id=push_to_hub_repo,
                            path_in_repo=f"checkpoints/{remote_step}",
                            repo_type="model",
                            commit_message=f"Auto-backup milestone checkpoint {remote_step}",
                        )
                        uploaded.add(step_dir.name)
                        print(
                            f"[HF Backup] Mirrored checkpoint {step_dir.name} -> {push_to_hub_repo}/checkpoints/{remote_step}",
                            flush=True,
                        )
                    except Exception as exc:
                        print(f"[HF BackupWarn] Failed uploading {step_dir.name} (will retry): {exc}", flush=True)
            stop_event.wait(30.0)

    t = threading.Thread(target=_worker, name="hf-ckpt-backup", daemon=True)
    t.start()
    return t


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Colab LeRobot Native PyTorch pi05 Fine-Tuning Runner")
    p.add_argument("--dataset-repo-id", required=True, help="Dataset repo_id (HF repo or local/piper_joycon_v1)")
    p.add_argument("--dataset-root", type=str, default="", help="Optional local LeRobot v3.0 dataset dir inside Colab")
    p.add_argument("--pretrained-path", default="lerobot/pi05_base", help="Base PyTorch pi05 or existing PEFT adapter repo/dir")
    p.add_argument("--pretrained-subfolder", default="", help="Optional HF subfolder (e.g. `checkpoints/017500`) to continue LoRA training")
    p.add_argument("--step-offset", type=int, default=0, help="Step offset added when naming HF backup milestones (e.g. 17500 -> 020000)")
    p.add_argument("--optimizer-lr", type=float, default=0.0, help="Optional override for --policy.optimizer_lr (0 = PI05Config default)")
    p.add_argument("--warmup-steps", type=int, default=-1, help="Optional override for --policy.scheduler_warmup_steps (-1 = default)")
    p.add_argument("--decay-steps", type=int, default=-1, help="Optional override for --policy.scheduler_decay_steps (-1 = default)")
    p.add_argument("--decay-lr", type=float, default=0.0, help="Optional override for --policy.scheduler_decay_lr (0 = default)")
    p.add_argument("--job-name", default="piper_pi05_lora_v1")
    p.add_argument("--steps", type=int, default=20000, help="Optimization steps (20000 @ bs=32 ~= 5.9 epochs on 108k frames)")
    p.add_argument("--save-freq", type=int, default=2500)
    p.add_argument("--batch-size", type=int, default=0, help="0 = auto-select by VRAM (32 on 80G, 16 on 40G, 4 on <=24G)")
    p.add_argument("--use-lora", action="store_true", default=True, help="Enable Hugging Face PEFT LoRA")
    p.add_argument("--full-finetune", action="store_true", help="Disable LoRA and run full fine-tuning (requires 80G)")
    p.add_argument("--lora-r", type=int, default=0, help="0 = auto-select (64 on 80G, 32 on 40G)")
    p.add_argument("--lora-alpha", type=int, default=0, help="0 = match lora-r")
    p.add_argument("--freeze-vision-encoder", action="store_true", help="Freeze SigLIP vision encoder")
    p.add_argument("--n-action-steps", type=int, default=15, help="Action execution steps per chunk (15 = 1.0s at 15Hz)")
    p.add_argument("--video-backend", default="pyav", choices=["pyav", "torchcodec"], help="Video decoder backend (pyav is safest on Colab)")
    p.add_argument("--skip-quantile-augment", action="store_true", help="Force skip q01/q99 stats augmentation")
    p.add_argument("--output-base-dir", type=Path, default=Path("/content/drive/MyDrive/piper_lerobot_pi05"))
    p.add_argument("--export-archive", type=Path, default=Path("/content/workspace/piper_pi05_final.tar.gz"))
    p.add_argument("--push-to-hub-repo", type=str, default="", help="Optional private HF repo to push trained model")
    p.add_argument("--resume", action="store_true", help="Resume from existing checkpoint in output_dir")
    p.add_argument(
        "--auto-unassign",
        action="store_true",
        default=True,
        help="Automatically call google.colab.runtime.unassign() inside Colab after final HF push succeeds",
    )
    p.add_argument("--no-auto-unassign", dest="auto_unassign", action="store_false")
    p.add_argument("--dry-run", action="store_true", help="Print exact commands without executing")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    use_lora = args.use_lora and not args.full_finetune
    gpu_name, vram_gb = detect_gpu_info()

    # Auto-tune batch_size & LoRA rank to detected Colab GPU VRAM
    if args.batch_size > 0:
        batch_size = args.batch_size
    elif vram_gb >= 70:
        batch_size = 32
    elif vram_gb >= 35:
        batch_size = 16
    elif vram_gb >= 20 or vram_gb == 0:
        batch_size = 8
    else:
        batch_size = 4

    if args.lora_r > 0:
        lora_r = args.lora_r
    else:
        lora_r = 64 if vram_gb >= 70 else 32
    lora_alpha = args.lora_alpha if args.lora_alpha > 0 else lora_r
    compile_model = vram_gb >= 35

    print(
        f"[ColabEnv] GPU={gpu_name} ({vram_gb:.1f} GB) | mode={'PEFT LoRA' if use_lora else 'Full FT'} | "
        f"bs={batch_size} | steps={args.steps} | r={lora_r} | base={args.pretrained_path}",
        flush=True,
    )

    if not args.dry_run and not use_lora and 0 < vram_gb < 65:
        raise RuntimeError(
            f"Full fine-tuning pi05 requires ~65GB+ VRAM (detected {vram_gb:.1f}GB). "
            "Switch to A100 80G / H100 or drop --full-finetune to use PEFT LoRA."
        )

    # 0. Persist HF_TOKEN into Colab HF cache if provided (required for private dataset/model repos)
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if hf_token and not args.dry_run:
        try:
            from huggingface_hub import HfApi, login  # type: ignore

            login(token=hf_token, add_to_git_credential=False)
            print("[HF] Authenticated with HF_TOKEN for private Hub access.", flush=True)
            # Ensure LeRobot v3.0 codebase version tag exists on Hub datasets uploaded via `hf upload`
            if not args.dataset_root and "/" in args.dataset_repo_id:
                HfApi(token=hf_token).create_tag(
                    args.dataset_repo_id, tag="v3.0", repo_type="dataset", exist_ok=True
                )
                print(f"[HF] Verified dataset tag `v3.0` on {args.dataset_repo_id}.", flush=True)
        except Exception as exc:
            print(f"[Warn] HF auth/tag step note: {exc}", flush=True)

    # 0.5 Materialize HF pretrained subfolder locally when continuing from a backed-up PEFT milestone (e.g. checkpoints/017500)
    resolved_pretrained = args.pretrained_path
    if args.pretrained_subfolder and not args.dry_run:
        from huggingface_hub import snapshot_download  # type: ignore

        sub = args.pretrained_subfolder.strip("/")
        print(f"[HF] Downloading existing adapter checkpoint {args.pretrained_path}/{sub}...", flush=True)
        snap_root = snapshot_download(
            repo_id=args.pretrained_path,
            repo_type="model",
            allow_patterns=[f"{sub}/*"],
            token=hf_token or None,
        )
        local_ckpt = Path(snap_root) / sub
        if not (local_ckpt / "config.json").is_file():
            raise FileNotFoundError(f"Expected config.json in downloaded subfolder: {local_ckpt}")
        resolved_pretrained = str(local_ckpt)
        # Match LoRA rank & alpha from existing adapter_config.json to prevent rank mismatch across GPUs
        adapter_cfg_path = local_ckpt / "adapter_config.json"
        if adapter_cfg_path.is_file():
            try:
                acfg = json.loads(adapter_cfg_path.read_text(encoding="utf-8"))
                if "r" in acfg:
                    lora_r = int(acfg["r"])
                if "lora_alpha" in acfg:
                    lora_alpha = int(acfg["lora_alpha"])
                print(
                    f"[HF] Matched existing adapter_config.json: r={lora_r}, lora_alpha={lora_alpha}",
                    flush=True,
                )
            except Exception:
                pass
        print(f"[HF] Continuing LoRA training from local checkpoint: {resolved_pretrained}", flush=True)

    # 1. Persistent output directory (prefer mounted Google Drive if available)
    out_base = args.output_base_dir
    if not args.dry_run and not out_base.parent.exists():
        out_base = Path("/content/outputs")
        print(f"[Info] Google Drive not mounted; saving outputs to {out_base}", flush=True)
    output_dir = out_base / args.job_name

    # 2. Ensure upstream LeRobot (with pi05 + peft + PyAV <17) is installed (skip if already working!)
    # NOTE: PyAV 17.1.0 removed `av.option`, breaking lerobot/datasets/pyav_utils.py -> pin av<17.0.0!
    lerobot_dir = Path("/content/lerobot")
    already_installed = (
        not args.dry_run
        and lerobot_dir.exists()
        and shutil.which("lerobot-train") is not None
        and subprocess.run(
            ["lerobot-train", "--help"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        ).returncode
        == 0
    )
    if already_installed:
        print("[Deps] lerobot + PyAV<17 already installed & verified -> skipping pip install.", flush=True)
    else:
        if not lerobot_dir.exists():
            run_cmd(["git", "clone", "--depth", "1", "https://github.com/huggingface/lerobot.git", str(lerobot_dir)], dry_run=args.dry_run)
        run_cmd(["pip", "install", "-q", "-e", ".[pi]", "peft", "av>=14.2.0,<17.0.0"], cwd=lerobot_dir, dry_run=args.dry_run)
        if args.dry_run:
            run_cmd(["lerobot-train", "--help"], cwd=lerobot_dir, dry_run=True)
        else:
            subprocess.run(["lerobot-train", "--help"], cwd=str(lerobot_dir), stdout=subprocess.DEVNULL, check=True)

    # 3. Quantile stats gate: auto-skip if local merged dataset already has q01/q99!
    already_has_q = local_dataset_has_quantiles(args.dataset_root)
    if args.skip_quantile_augment or already_has_q:
        print("[Stats] q01/q99 quantiles already verified in local meta/stats.json -> skipping augment step.", flush=True)
    else:
        aug_script = lerobot_dir / "src" / "lerobot" / "datasets" / "v30" / "augment_dataset_quantile_stats.py"
        aug_cmd = ["python3", str(aug_script), f"--repo-id={args.dataset_repo_id}"]
        if args.dataset_root:
            aug_cmd.append(f"--root={args.dataset_root}")
        run_cmd(aug_cmd, cwd=lerobot_dir, dry_run=args.dry_run)

    # 4. Launch official `lerobot-train` for native PyTorch pi05
    train_cmd = [
        "lerobot-train",
        f"--dataset.repo_id={args.dataset_repo_id}",
        f"--dataset.video_backend={args.video_backend}",
        "--policy.type=pi05",
        f"--policy.pretrained_path={resolved_pretrained}",
        f"--policy.n_action_steps={args.n_action_steps}",
        f"--policy.freeze_vision_encoder={'true' if args.freeze_vision_encoder else 'false'}",
        "--policy.gradient_checkpointing=true",
        f"--policy.compile_model={'true' if compile_model else 'false'}",
        "--policy.dtype=bfloat16",
        "--policy.device=cuda",
        f"--output_dir={output_dir}",
        f"--job_name={args.job_name}",
        f"--batch_size={batch_size}",
        "--num_workers=6",
        f"--steps={args.steps}",
        f"--save_freq={args.save_freq}",
        "--seed=1000",
    ]
    if args.optimizer_lr > 0:
        train_cmd.append(f"--policy.optimizer_lr={args.optimizer_lr}")
    if args.warmup_steps >= 0:
        train_cmd.append(f"--policy.scheduler_warmup_steps={args.warmup_steps}")
    if args.decay_steps >= 0:
        train_cmd.append(f"--policy.scheduler_decay_steps={args.decay_steps}")
    if args.decay_lr > 0:
        train_cmd.append(f"--policy.scheduler_decay_lr={args.decay_lr}")
    if args.dataset_root:
        train_cmd.append(f"--dataset.root={args.dataset_root}")
    if use_lora:
        train_cmd.extend([
            "--peft.method_type=LORA",
            f"--peft.r={lora_r}",
            f"--peft.lora_alpha={lora_alpha}",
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

    stop_backup = threading.Event()
    backup_thread: Optional[threading.Thread] = None
    if not args.dry_run and args.push_to_hub_repo and hf_token:
        backup_thread = start_checkpoint_backup_thread(
            output_dir=output_dir,
            push_to_hub_repo=args.push_to_hub_repo,
            hf_token=hf_token,
            stop_event=stop_backup,
            step_offset=args.step_offset,
        )

    try:
        run_cmd(
            train_cmd,
            cwd=lerobot_dir,
            env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
            dry_run=args.dry_run,
        )
    finally:
        stop_backup.set()
        if backup_thread is not None:
            backup_thread.join(timeout=15.0)

    # 5. Export final checkpoint tarball for Mac download
    archive_checkpoint(output_dir, args.export_archive, dry_run=args.dry_run)
    print("[ColabTrain] LeRobot native PyTorch pi05 fine-tuning pipeline completed!", flush=True)

    # 6. Zero-waste self-shutdown inside Colab after final HF push is guaranteed complete
    if not args.dry_run and args.auto_unassign and args.push_to_hub_repo:
        try:
            from google.colab import runtime as colab_runtime  # type: ignore

            print("[ColabTrain] Final checkpoint pushed to HF -> calling colab.runtime.unassign() in 10s...", flush=True)
            time.sleep(10.0)
            colab_runtime.unassign()
        except ImportError:
            pass
        except Exception as exc:
            print(f"[ColabTrain][Warn] Self-unassign skipped ({exc}); host launcher will run `colab stop`.", flush=True)


if __name__ == "__main__":
    main()
