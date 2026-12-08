#!/usr/bin/env bash
# ==============================================================================
# 【租用 GPU 服务器一键训练脚本】LeRobot 原生 PyTorch π₀.₅ + PEFT LoRA (90-100 集实战配置)
# 适用：AutoDL / 恒源云 / Vast.ai / RunPod（推荐单卡 A100 80G / A800 80G / H100，或 A100 40G / 4090）
#
# 特点：
#   1. 支持直接读取上传到租卡本机的 merged LeRobot v3.0 目录 (`DATASET_ROOT`)，无需反复上传 HF；
#   2. 国内租卡自动启用 `HF_ENDPOINT=https://hf-mirror.com` 加速拉取 `lerobot/pi05_base`；
#   3. 根据 `nvidia-smi` 显存自动匹配最优 batch_size / LoRA rank / steps；
#   4. 全程开 bfloat16 + gradient_checkpointing，支持断点续训 (`RESUME=true`)。
#
# 用法示例（在租用 GPU 服务器上运行）：
#   # 1) 本地目录模式（推荐，把 Mac 上打包好的 joycon_merged_lerobot_v30.tar 上传解压后直接训）：
#   DATASET_ROOT=/root/autodl-tmp/joycon_merged_lerobot_v30 \
#   DATASET_REPO_ID=local/piper_joycon_v1 \
#   JOB_NAME=piper_pi05_lora_v1 \
#   bash train_colab/run_gpu_train_pi05.sh
#
#   # 2) Hugging Face Hub 模式：
#   DATASET_REPO_ID=your_hf_user/piper_joycon_v1 \
#   HF_TOKEN=hf_xxxxxx \
#   JOB_NAME=piper_pi05_lora_v1 \
#   bash train_colab/run_gpu_train_pi05.sh
# ==============================================================================
set -euo pipefail

DATASET_REPO_ID="${DATASET_REPO_ID:-local/piper_joycon_v1}"
DATASET_ROOT="${DATASET_ROOT:-}"
PRETRAINED_PATH="${PRETRAINED_PATH:-lerobot/pi05_base}"
JOB_NAME="${JOB_NAME:-piper_pi05_lora_v1}"
OUTPUT_DIR="${OUTPUT_DIR:-./outputs/train/${JOB_NAME}}"
SAVE_FREQ="${SAVE_FREQ:-2500}"
PUSH_TO_HUB_REPO="${PUSH_TO_HUB_REPO:-}"
RESUME="${RESUME:-false}"
USE_HF_MIRROR="${USE_HF_MIRROR:-true}"
DRY_RUN="${DRY_RUN:-false}"

if [[ "${USE_HF_MIRROR}" == "true" && -z "${HF_ENDPOINT:-}" ]]; then
  export HF_ENDPOINT="https://hf-mirror.com"
fi
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# 自动探测单卡显存 (GB)
VRAM_GB=0
if command -v nvidia-smi >/dev/null 2>&1; then
  VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
  VRAM_GB=$((VRAM_MB / 1024))
fi

# 针对 ~95,000 帧 (90-100 集 @ 15Hz) 自动选择显存安全且覆盖 4-6 epochs 的最优超参
if [[ -z "${BATCH_SIZE:-}" ]]; then
  if (( VRAM_GB >= 70 )); then
    BATCH_SIZE=32; STEPS="${STEPS:-20000}"; LORA_R="${LORA_R:-64}"; COMPILE_MODEL="${COMPILE_MODEL:-true}"
  elif (( VRAM_GB >= 35 )); then
    BATCH_SIZE=16; STEPS="${STEPS:-25000}"; LORA_R="${LORA_R:-32}"; COMPILE_MODEL="${COMPILE_MODEL:-true}"
  else
    BATCH_SIZE=4;  STEPS="${STEPS:-30000}"; LORA_R="${LORA_R:-32}"; COMPILE_MODEL="${COMPILE_MODEL:-false}"
  fi
else
  STEPS="${STEPS:-20000}"
  LORA_R="${LORA_R:-64}"
  COMPILE_MODEL="${COMPILE_MODEL:-true}"
fi
LORA_ALPHA="${LORA_ALPHA:-${LORA_R}}"

echo "============================================================"
echo "[GPU Train] LeRobot 原生 PyTorch pi05 + PEFT LoRA"
echo "  GPU VRAM:        ${VRAM_GB} GB"
echo "  Dataset Repo:    ${DATASET_REPO_ID}"
echo "  Dataset Root:    ${DATASET_ROOT:-<HF Hub>}"
echo "  Pretrained Base: ${PRETRAINED_PATH}"
echo "  Hyperparams:     batch_size=${BATCH_SIZE} | steps=${STEPS} | LoRA r=${LORA_R}/alpha=${LORA_ALPHA} | compile=${COMPILE_MODEL}"
echo "  Output Dir:      ${OUTPUT_DIR}"
echo "  HF_ENDPOINT:     ${HF_ENDPOINT:-default}"
echo "============================================================"

CMD=(
  lerobot-train
  "--dataset.repo_id=${DATASET_REPO_ID}"
  "--policy.type=pi05"
  "--policy.pretrained_path=${PRETRAINED_PATH}"
  "--policy.n_action_steps=15"
  "--policy.gradient_checkpointing=true"
  "--policy.compile_model=${COMPILE_MODEL}"
  "--policy.dtype=bfloat16"
  "--policy.device=cuda"
  "--peft.method_type=LORA"
  "--peft.r=${LORA_R}"
  "--peft.lora_alpha=${LORA_ALPHA}"
  "--output_dir=${OUTPUT_DIR}"
  "--job_name=${JOB_NAME}"
  "--batch_size=${BATCH_SIZE}"
  "--num_workers=8"
  "--steps=${STEPS}"
  "--save_freq=${SAVE_FREQ}"
  "--seed=1000"
)

if [[ -n "${DATASET_ROOT}" ]]; then
  CMD+=("--dataset.root=${DATASET_ROOT}")
fi
if [[ -n "${PUSH_TO_HUB_REPO}" ]]; then
  CMD+=("--policy.push_to_hub=true" "--policy.repo_id=${PUSH_TO_HUB_REPO}")
else
  CMD+=("--policy.push_to_hub=false")
fi
if [[ "${RESUME}" == "true" ]]; then
  CMD+=("--resume=true")
fi

echo "[CMD] ${CMD[*]}"
if [[ "${DRY_RUN}" == "true" ]]; then
  exit 0
fi

# 检查环境是否已安装 lerobot[pi] + peft
if ! command -v lerobot-train >/dev/null 2>&1; then
  echo "[Error] 未检测到 lerobot-train。请先在租卡机执行："
  echo '  git clone --depth 1 https://github.com/huggingface/lerobot.git /root/lerobot'
  echo '  cd /root/lerobot && pip install -e ".[pi,remote]" peft grpcio'
  exit 1
fi

"${CMD[@]}"

echo ""
echo "============================================================"
echo "[Done] 训练完成！权重位于：${OUTPUT_DIR}/checkpoints/last/pretrained_model"
echo "可直接在本机启动官方推理服务接真机测试："
echo "  PORT=8000 FPS=15 bash server_deploy/start_vla_server.sh"
echo "============================================================"
