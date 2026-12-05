#!/usr/bin/env bash
# ==============================================================================
# 【租用 GPU 卡 1】启动 Hugging Face LeRobot 原生 PyTorch π₀.₅ 远程推理服务 (port 8000)
# 同时服务于：
#   - 项目 A：Linux 控臂电脑 (client_piper / lerobot remote RTC 客户端)
#   - 项目 B：RPent / Harness VLA 的 --vla-endpoint (pi0_pick)
#
# 用法示例：
#   # 加载 Colab 训好的 LoRA / 合并权重
#   POLICY_PATH=$HOME/checkpoints/piper_pi05_lora_v1/pretrained_model \
#   bash server_deploy/start_vla_server.sh
#
#   # 或直接加载 Hugging Face 私有库权重
#   POLICY_PATH=your_hf_user/piper-pi05-lora \
#   bash server_deploy/start_vla_server.sh
# ==============================================================================
set -euo pipefail

POLICY_PATH="${POLICY_PATH:-lerobot/pi05_base}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"
FPS="${FPS:-15}"

echo "============================================================"
echo "[GPU Card 1] 启动 LeRobot 原生 PyTorch π₀.₅ Policy Server"
echo "  GPU:         CUDA_VISIBLE_DEVICES=${CUDA_DEVICE}"
echo "  Checkpoint:  ${POLICY_PATH}"
echo "  Control FPS: ${FPS} Hz (匹配真实采集数据)"
echo "  Endpoint:    ${HOST}:${PORT}"
echo "============================================================"

if command -v lerobot-policy-server >/dev/null 2>&1; then
  CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" \
  lerobot-policy-server \
    --host="${HOST}" \
    --port="${PORT}" \
    --fps="${FPS}"
else
  CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" \
  python3 -m lerobot.async_inference.policy_server \
    --host="${HOST}" \
    --port="${PORT}" \
    --fps="${FPS}"
fi
