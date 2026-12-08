#!/usr/bin/env bash
# ==============================================================================
# 【租用 GPU 卡 1】启动 Hugging Face LeRobot 官方原生 PyTorch π₀.₅ 远程推理服务 (port 8000)
# 兼容 LeRobot v0.7+ (`lerobot[remote]` / `lerobot-policy-server`) 与 v0.4-0.6 (`lerobot.async_inference`)。
#
# 同时服务于：
#   - 项目 A：Linux 控臂宿主机 (`client_piper/run_inference.py --ros2 --policy-path <ckpt>`)
#   - 项目 B：RPent / Harness VLA 的冻结局部抓取原语 (`pi0_pick`)
#
# 注意：官方 `lerobot-policy-server` 是无状态 gRPC 服务，具体模型路径 (`lerobot/pi05_base`
# 或微调后的本地/HF 权重路径) 由客户端连接时通过 `RemotePolicyConfig` 动态下发加载。
#
# 用法示例：
#   HOST=0.0.0.0 PORT=8000 FPS=15 CUDA_DEVICE=0 bash server_deploy/start_vla_server.sh
# ==============================================================================
set -euo pipefail

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"
FPS="${FPS:-15}"

echo "============================================================"
echo "[GPU Card 1] 启动官方 LeRobot Policy Server (PyTorch pi05 + RTC)"
echo "  GPU:         CUDA_VISIBLE_DEVICES=${CUDA_DEVICE}"
echo "  Control FPS: ${FPS} Hz (严格对齐真实 LeRobot v3.0 采集帧率)"
echo "  gRPC Listen: ${HOST}:${PORT}"
echo "============================================================"

if command -v lerobot-policy-server >/dev/null 2>&1; then
  CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" \
  lerobot-policy-server \
    --host="${HOST}" \
    --port="${PORT}" \
    --fps="${FPS}"
elif python3 -c "import lerobot.remote.policy_server" >/dev/null 2>&1; then
  CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" \
  python3 -m lerobot.remote.policy_server \
    --host="${HOST}" \
    --port="${PORT}" \
    --fps="${FPS}"
elif python3 -c "import lerobot.async_inference.policy_server" >/dev/null 2>&1; then
  CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" \
  python3 -m lerobot.async_inference.policy_server \
    --host="${HOST}" \
    --port="${PORT}" \
    --fps="${FPS}"
else
  echo "[Error] 未检测到官方 LeRobot 远程推理模块。请先在租卡 1 上安装："
  echo '  git clone --depth 1 https://github.com/huggingface/lerobot.git ~/lerobot'
  echo '  cd ~/lerobot && pip install -e ".[pi,remote]" peft grpcio "av>=14.2.0,<17.0.0"'
  exit 1
fi
