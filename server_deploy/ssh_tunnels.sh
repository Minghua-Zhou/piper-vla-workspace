#!/usr/bin/env bash
# ==============================================================================
# 【在 Linux 控臂电脑上运行】建立通往双租用显卡服务器的稳定 SSH 本地端口转发隧道
#   - 租用显卡 1 (π₀.₅ VLA 服务):  本地 127.0.0.1:8000 -> GPU1:8000
#   - 租用显卡 2 (SAM 3 定位服务): 本地 127.0.0.1:8001 -> GPU2:8001 (仅项目 B 需要)
#
# 用法示例：
#   # 仅项目 A（单开卡 1）
#   VLA_SSH="root@connect.westb.seetacloud.com" VLA_SSH_PORT=12345 \
#   bash server_deploy/ssh_tunnels.sh
#
#   # 项目 B（同时打通双卡分卡部署）
#   VLA_SSH="root@gpu1.example.com" VLA_SSH_PORT=22 \
#   SAM3_SSH="root@gpu2.example.com" SAM3_SSH_PORT=22 \
#   bash server_deploy/ssh_tunnels.sh
# ==============================================================================
set -euo pipefail

VLA_SSH="${VLA_SSH:-}"
VLA_SSH_PORT="${VLA_SSH_PORT:-22}"
VLA_LOCAL_PORT="${VLA_LOCAL_PORT:-8000}"
VLA_REMOTE_PORT="${VLA_REMOTE_PORT:-8000}"

SAM3_SSH="${SAM3_SSH:-}"
SAM3_SSH_PORT="${SAM3_SSH_PORT:-22}"
SAM3_LOCAL_PORT="${SAM3_LOCAL_PORT:-8001}"
SAM3_REMOTE_PORT="${SAM3_REMOTE_PORT:-8001}"

if [[ -z "${VLA_SSH}" ]]; then
  echo "[Error] 请先设置 VLA_SSH 环境变量，例如："
  echo "  VLA_SSH='root@your-gpu1-host' VLA_SSH_PORT=22 bash server_deploy/ssh_tunnels.sh"
  exit 1
fi

PIDS=()
cleanup() {
  echo ""
  echo "[Tunnel] 关闭所有 SSH 端口转发..."
  for pid in "${PIDS[@]}"; do
    kill "${pid}" >/dev/null 2>&1 || true
  done
}
trap cleanup EXIT INT TERM

echo "[Tunnel 1] 映射 GPU 卡 1 (π₀.₅): 127.0.0.1:${VLA_LOCAL_PORT} -> ${VLA_SSH}:${VLA_REMOTE_PORT}"
ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
  -p "${VLA_SSH_PORT}" \
  -L "${VLA_LOCAL_PORT}:127.0.0.1:${VLA_REMOTE_PORT}" \
  "${VLA_SSH}" &
PIDS+=($!)

if [[ -n "${SAM3_SSH}" ]]; then
  echo "[Tunnel 2] 映射 GPU 卡 2 (SAM 3): 127.0.0.1:${SAM3_LOCAL_PORT} -> ${SAM3_SSH}:${SAM3_REMOTE_PORT}"
  ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
    -p "${SAM3_SSH_PORT}" \
    -L "${SAM3_LOCAL_PORT}:127.0.0.1:${SAM3_REMOTE_PORT}" \
    "${SAM3_SSH}" &
  PIDS+=($!)
else
  echo "[Tunnel 2] 未设置 SAM3_SSH，仅开启卡 1（项目 A 模式）。"
fi

echo "[Tunnel] 隧道已就绪！按 Ctrl+C 退出。"
wait
