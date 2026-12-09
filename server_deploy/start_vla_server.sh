#!/usr/bin/env bash
# ==============================================================================
# 【租用 GPU 卡 1】启动 LeRobot 原生 PyTorch π₀.₅ + PEFT LoRA + 官方 RTC 推理服务 (port 8000)
#
# 默认模式 (`SERVER_MODE=http_rtc`, 强烈推荐):
#   直接加载官方 `lerobot` `PI05Policy` + PEFT LoRA + `make_pre_post_processors` + 官方 `RTCConfig`
#   通过 `server_deploy/pi05_rtc_server.py` 对外提供 `/health`、`/infer`、`/reset`，
#   让 Linux 控臂机零 PyTorch / LeRobot / gRPC 依赖冲突，一次跑通 Sync vs RTC 真机消融！
#
# 可选模式 (`SERVER_MODE=lerobot_grpc`):
#   启动上游 `lerobot-policy-server` gRPC 服务。
#
# 用法示例（在租卡 1 上运行）：
#   HF_TOKEN="hf_你的Token" \
#   POLICY_PATH="goldfish333/piper_pi05_lora_v1" \
#   PORT=8000 RTC_ENABLED=true \
#   bash server_deploy/start_vla_server.sh
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"
FPS="${FPS:-15}"
POLICY_PATH="${POLICY_PATH:-goldfish333/piper_pi05_lora_v1}"
POLICY_SUBFOLDER="${POLICY_SUBFOLDER:-}"
RTC_ENABLED="${RTC_ENABLED:-true}"
EXECUTION_HORIZON="${EXECUTION_HORIZON:-15}"
SERVER_MODE="${SERVER_MODE:-http_rtc}"

echo "============================================================"
echo "[GPU Card 1] 启动 LeRobot PyTorch π₀.₅ + PEFT LoRA 推理服务"
echo "  Mode:        ${SERVER_MODE}"
echo "  Policy:      ${POLICY_PATH}${POLICY_SUBFOLDER:+/${POLICY_SUBFOLDER}}"
echo "  GPU:         CUDA_VISIBLE_DEVICES=${CUDA_DEVICE}"
echo "  RTC Enabled: ${RTC_ENABLED} (execution_horizon=${EXECUTION_HORIZON})"
echo "  Listen:      ${HOST}:${PORT} (15 Hz contract)"
echo "============================================================"

if [[ "${SERVER_MODE}" == "http_rtc" ]]; then
  if ! python3 -c "import torch, lerobot, PIL" >/dev/null 2>&1; then
    echo "[Error] 未检测到 lerobot / torch / Pillow。请先在租卡 1 上安装："
    echo '  git clone --depth 1 https://github.com/huggingface/lerobot.git ~/lerobot'
    echo '  cd ~/lerobot && pip install -e ".[pi]" peft Pillow "av>=14.2.0,<17.0.0"'
    exit 1
  fi
  RTC_FLAG="--rtc-enabled"
  if [[ "${RTC_ENABLED}" != "true" ]]; then
    RTC_FLAG="--no-rtc"
  fi
  SUB_ARGS=()
  if [[ -n "${POLICY_SUBFOLDER}" ]]; then
    SUB_ARGS+=(--subfolder "${POLICY_SUBFOLDER}")
  fi
  CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" \
  python3 -u "${SCRIPT_DIR}/pi05_rtc_server.py" \
    --policy-path "${POLICY_PATH}" \
    ${SUB_ARGS[@]+"${SUB_ARGS[@]}"} \
    --host "${HOST}" \
    --port "${PORT}" \
    "${RTC_FLAG}" \
    --execution-horizon "${EXECUTION_HORIZON}"
elif command -v lerobot-policy-server >/dev/null 2>&1; then
  CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" \
  lerobot-policy-server \
    --host="${HOST}" \
    --port="${PORT}" \
    --fps="${FPS}"
else
  echo "[Error] 未检测到 lerobot-policy-server。请检查安装或改用默认 SERVER_MODE=http_rtc。"
  exit 1
fi
