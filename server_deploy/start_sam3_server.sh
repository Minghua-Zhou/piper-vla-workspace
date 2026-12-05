#!/usr/bin/env bash
# ==============================================================================
# 【租用 GPU 卡 2】项目 B (RPent / Harness VLA) 专用 SAM 3 视觉定位服务端 (端口 8001)
# 与 GPU 卡 1 上的 OpenPI π₀.₅ 彻底分卡隔离，避免双大模型同卡 OOM 与显存争抢。
#
# 用法（在租用显卡 2 上运行）：
#   RPENT_DIR=$HOME/RPent PORT=8001 CUDA_DEVICE=0 bash server_deploy/start_sam3_server.sh
# ==============================================================================
set -euo pipefail

RPENT_DIR="${RPENT_DIR:-$HOME/RPent}"
PORT="${PORT:-8001}"
HOST="${HOST:-0.0.0.0}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"

if [[ ! -d "${RPENT_DIR}" ]]; then
  echo "[Error] 未找到 RPent 仓库: ${RPENT_DIR}"
  echo "请先在租用显卡 2 上克隆并安装 RPent："
  echo "  git clone https://github.com/RLinf/RPent.git ${RPENT_DIR}"
  echo "  cd ${RPENT_DIR} && ./rpent-install.sh"
  exit 1
fi

echo "============================================================"
echo "[GPU Card 2] 启动 SAM 3 Grounding Service (--sam3-endpoint)"
echo "  GPU:       CUDA_VISIBLE_DEVICES=${CUDA_DEVICE}"
echo "  Endpoint:  http://${HOST}:${PORT}"
echo "============================================================"

cd "${RPENT_DIR}"
# 注意：实际模块入口以你克隆的 RPent 最新版为准，下方自动探测官方 SAM3 服务脚本
if [[ -f "services/sam3_server.py" ]]; then
  CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" uv run python services/sam3_server.py --host "${HOST}" --port "${PORT}"
elif [[ -f "rpent/services/sam3_server.py" ]]; then
  CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}" uv run python -m rpent.services.sam3_server --host "${HOST}" --port "${PORT}"
else
  echo "[Info] 请在 ${RPENT_DIR} 中查看 SAM3 服务启动入口（grep -rn 'sam3' ${RPENT_DIR}）并更新本行命令。"
  exit 1
fi
