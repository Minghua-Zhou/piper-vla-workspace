#!/usr/bin/env bash
# ==============================================================================
# 【Mac 一键打包同步脚本】将轻量化运行/部署代码打成纯净 tar.gz (< 200 KB)
# 自动排除 .venv / .git / third_party / outputs / checkpoints / __pycache__ / macOS ._* 扩展属性，
# 一次打包即可同时分发到：
#   1. Ubuntu + ROS 2 Jazzy 控臂宿主机
#   2. 租用 GPU 卡 1 (pi05_rtc_server.py)
#   3. 租用 GPU 卡 2 (sam3_grounding_server.py)
#
# 用法：
#   bash scripts/pack_for_deploy.sh
#   # 如需顺手 scp 直传到 Linux 控臂机：
#   ROBOT_HOST="minghuaz@<LinuxIP>" bash scripts/pack_for_deploy.sh
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${REPO_ROOT}/outputs"
OUT_TAR="${OUT_TAR:-${OUT_DIR}/piper_vla_deploy.tar.gz}"
ROBOT_HOST="${ROBOT_HOST:-}"
ROBOT_DEST="${ROBOT_DEST:-~/piper-vla-workspace}"

mkdir -p "$(dirname "${OUT_TAR}")"

INCLUDE_ITEMS=(
  client_piper
  rpent_piper
  server_deploy
  configs
  train_colab
  DEPLOY_RUNBOOK.md
  pyproject.toml
)

cd "${REPO_ROOT}"

# Verify all required directories/files exist before packing
for item in "${INCLUDE_ITEMS[@]}"; do
  if [[ ! -e "${item}" ]]; then
    echo "[Error] Missing required path: ${item}" >&2
    exit 1
  fi
done

TAR_EXTRA=()
if tar --help 2>&1 | grep -q -- '--no-xattrs'; then
  TAR_EXTRA+=(--no-xattrs)
fi

COPYFILE_DISABLE=1 tar ${TAR_EXTRA[@]+"${TAR_EXTRA[@]}"} \
  --exclude='__pycache__' \
  --exclude='*.pyc' \
  --exclude='.DS_Store' \
  --exclude='._*' \
  -czf "${OUT_TAR}" \
  "${INCLUDE_ITEMS[@]}"

FILE_COUNT=$(tar -tzf "${OUT_TAR}" | wc -l | tr -d ' ')
SIZE_STR=$(du -sh "${OUT_TAR}" | awk '{print $1}')

echo "=================================================================="
echo "[Pack OK] 已生成零冗余真机部署包："
echo "  文件: ${OUT_TAR} (${SIZE_STR}, ${FILE_COUNT} 个条目)"
echo "=================================================================="
echo "1) 传到 Ubuntu + ROS 2 Jazzy 控臂机并解压："
echo "     scp ${OUT_TAR} minghuaz@<Linux主机IP>:~/"
echo "     ssh minghuaz@<Linux主机IP> 'mkdir -p ~/piper-vla-workspace && tar -xzf ~/piper_vla_deploy.tar.gz -C ~/piper-vla-workspace'"
echo ""
echo "2) 传到租卡 1 / 租卡 2（AutoDL 等）："
echo "     scp -P <端口> ${OUT_TAR} root@<租卡主机>:~/"
echo "     ssh -p <端口> root@<租卡主机> 'mkdir -p ~/piper-vla-workspace && tar -xzf ~/piper_vla_deploy.tar.gz -C ~/piper-vla-workspace'"
echo "=================================================================="

if [[ -n "${ROBOT_HOST}" ]]; then
  echo "[Sync] 检测到 ROBOT_HOST=${ROBOT_HOST}，正在自动上传并解压到 ${ROBOT_DEST}..."
  scp "${OUT_TAR}" "${ROBOT_HOST}:~/piper_vla_deploy.tar.gz"
  ssh "${ROBOT_HOST}" "mkdir -p ${ROBOT_DEST} && tar -xzf ~/piper_vla_deploy.tar.gz -C ${ROBOT_DEST}"
  echo "[Sync OK] 已同步至 ${ROBOT_HOST}:${ROBOT_DEST}"
fi
