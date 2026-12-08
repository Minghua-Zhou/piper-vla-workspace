#!/usr/bin/env bash
# ==============================================================================
# 【租用 GPU 卡 2】项目 B (RPent / Harness VLA) 专用 Meta SAM 3 视觉定位服务 (端口 8001)
# 与 GPU 卡 1 上的 LeRobot π₀.₅ 彻底分卡隔离，避免双大模型同卡 OOM 与显存争抢。
#
# 模型下载（对齐 RLinf/RPent 官方指南）：
#   pip install -U modelscope
#   modelscope download --model facebook/sam3 sam3.pt --local_dir ./checkpoints/sam3
#
# 用法（在租用显卡 2 上运行）：
#   SAM3_CHECKPOINT_PATH="$PWD/checkpoints/sam3/sam3.pt" \
#   PORT=8001 CUDA_DEVICE=0 \
#   bash server_deploy/start_sam3_server.sh
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${PORT:-8001}"
HOST="${HOST:-0.0.0.0}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"
SAM3_CHECKPOINT_PATH="${SAM3_CHECKPOINT_PATH:-}"
SCORE_THRESHOLD="${SCORE_THRESHOLD:-0.25}"

echo "============================================================"
echo "[GPU Card 2] 启动 Meta SAM 3 Grounding Service (--sam3-endpoint)"
echo "  GPU:        CUDA_VISIBLE_DEVICES=${CUDA_DEVICE}"
echo "  Checkpoint: ${SAM3_CHECKPOINT_PATH:-<HF default facebook/sam3>}"
echo "  Endpoint:   http://${HOST}:${PORT}"
echo "============================================================"

if ! python3 -c "import torch, sam3, PIL" >/dev/null 2>&1; then
  echo "[Error] 未检测到 sam3 / torch / Pillow。请先在租卡 2 上安装 Meta SAM 3："
  echo "  pip install git+https://github.com/facebookresearch/sam3.git Pillow"
  echo "  pip install -U modelscope && modelscope download --model facebook/sam3 sam3.pt --local_dir ./checkpoints/sam3"
  exit 1
fi

ARGS=(
  --host "${HOST}"
  --port "${PORT}"
  --score-threshold "${SCORE_THRESHOLD}"
)
if [[ -n "${SAM3_CHECKPOINT_PATH}" ]]; then
  ARGS+=(--checkpoint "${SAM3_CHECKPOINT_PATH}")
fi

CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" \
python3 -u "${SCRIPT_DIR}/sam3_grounding_server.py" "${ARGS[@]}"
