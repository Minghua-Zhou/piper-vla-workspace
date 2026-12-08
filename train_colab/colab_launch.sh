#!/usr/bin/env bash
# ==============================================================================
# Mac 本机一键遥控 Google Colab (5x Ultra) 跑 LeRobot 原生 PyTorch π₀.₅ LoRA 微调
# 严格对齐已安装的 google-colab-cli (0.8.1)，支持两种数据输入方式：
#
#   方式 1【最省事 · 免传 HF Hub】：直接把 Mac 上合并好的目录通过 `colab ssh` 隧道流式传进 Colab！
#     LOCAL_DATASET_DIR=/Users/goldfish/joycon_merged_lerobot_v30 \
#     GPU_TYPE=A100 \
#     JOB_NAME=piper_pi05_lora_v1 \
#     bash train_colab/colab_launch.sh
#
#   方式 2【HF 私有数据集模式】：Colab 机房直连 Hugging Face 15 秒极速拉取（推荐多次复训）
#     DATASET_REPO_ID="your_hf_user/piper_joycon_v1" \
#     HF_TOKEN="hf_xxxxxxxx" \
#     PUSH_TO_HUB_REPO="your_hf_user/piper_pi05_lora_v1" \
#     GPU_TYPE=A100 \
#     bash train_colab/colab_launch.sh
#
# 首次使用前请先在终端完成一次浏览器 OAuth 登录：
#   source ~/.zshrc && colab sessions
# ==============================================================================
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"

GPU_TYPE="${GPU_TYPE:-A100}"                      # 5x Ultra 推荐 A100 (40G/80G) 或 H100 (80G)
HIGH_MEM="${HIGH_MEM:-false}"                     # 默认 Standard 避免 A100/H100 High-RAM 稀缺报 503（标配已有 83GB+ 内存）
LOCAL_DATASET_DIR="${LOCAL_DATASET_DIR:-}"        # 方式 1：本机已合并的 LeRobot v3.0 目录
DATASET_REPO_ID="${DATASET_REPO_ID:-local/piper_joycon_v1}"
JOB_NAME="${JOB_NAME:-piper_pi05_lora_v1}"
STEPS="${STEPS:-20000}"
BATCH_SIZE="${BATCH_SIZE:-0}"                     # 0 = 按 Colab 实分显存自动选 (80G->32, 40G->16)
LORA_R="${LORA_R:-0}"                             # 0 = 按显存自动选 (80G->64, 40G->32)
PUSH_TO_HUB_REPO="${PUSH_TO_HUB_REPO:-}"          # 可选：训完直推 HF 私有库，租卡 1 推理秒拉
LOCAL_OUT_DIR="${LOCAL_OUT_DIR:-./checkpoints/${JOB_NAME}}"
SESSION_NAME="${SESSION_NAME:-piper-pi05-${JOB_NAME}}"
DRY_RUN="${DRY_RUN:-false}"

if [[ -z "${LOCAL_DATASET_DIR}" && "${DATASET_REPO_ID}" == "local/piper_joycon_v1" ]]; then
  echo "[Error] 请指定 LOCAL_DATASET_DIR（如 /Users/goldfish/joycon_merged_lerobot_v30）或 DATASET_REPO_ID（HF 仓库名）"
  exit 1
fi

if [[ -n "${LOCAL_DATASET_DIR}" && ! -d "${LOCAL_DATASET_DIR}" ]]; then
  echo "[Error] LOCAL_DATASET_DIR 不存在: ${LOCAL_DATASET_DIR}"
  exit 1
fi

if ! command -v colab >/dev/null 2>&1; then
  echo "[Error] 未检测到 google-colab-cli。请先在本机终端运行：bash scripts/setup_mac_dev.sh"
  exit 1
fi

mkdir -p "${LOCAL_OUT_DIR}"

REMOTE_ARCHIVE="/content/workspace/${JOB_NAME}_final.tar.gz"
LOCAL_ARCHIVE="${LOCAL_OUT_DIR}/${JOB_NAME}_final.tar.gz"
LOCAL_LOG_NB="${LOCAL_OUT_DIR}/${JOB_NAME}_colab_log.ipynb"
REMOTE_DATASET_ROOT="/content/datasets/piper_joycon_v1"

# 构造供 `colab exec` 执行的 Python 引导参数
PY_ARGS=(
  --dataset-repo-id "${DATASET_REPO_ID}"
  --job-name "${JOB_NAME}"
  --steps "${STEPS}"
  --batch-size "${BATCH_SIZE}"
  --lora-r "${LORA_R}"
  --export-archive "${REMOTE_ARCHIVE}"
)
if [[ -n "${LOCAL_DATASET_DIR}" ]]; then
  PY_ARGS+=(--dataset-root "${REMOTE_DATASET_ROOT}" --skip-quantile-augment)
fi
if [[ -n "${PUSH_TO_HUB_REPO}" ]]; then
  PY_ARGS+=(--push-to-hub-repo "${PUSH_TO_HUB_REPO}")
fi

NEW_ARGS=(new -s "${SESSION_NAME}" --gpu "${GPU_TYPE}")
if [[ "${HIGH_MEM}" == "true" ]]; then
  NEW_ARGS+=(--high-mem)
fi

SSH_OPTS=(
  -o "ProxyCommand=colab ssh --proxy-mode -s ${SESSION_NAME}"
  -o StrictHostKeyChecking=no
  -o UserKnownHostsFile=/dev/null
  -o LogLevel=ERROR
)

if [[ "${DRY_RUN}" == "true" ]]; then
  echo "[DryRun] colab ${NEW_ARGS[*]}"
  if [[ -n "${LOCAL_DATASET_DIR}" ]]; then
    echo "[DryRun] tar -cf - -C '${LOCAL_DATASET_DIR}' . | ssh <colab-proxy:${SESSION_NAME}> 'mkdir -p ${REMOTE_DATASET_ROOT} && tar -xf - -C ${REMOTE_DATASET_ROOT}'"
  fi
  echo "[DryRun] ssh <colab-proxy:${SESSION_NAME}> 'mkdir -p /content/workspace && cat > /content/workspace/colab_train_lerobot_pi05.py' < train_colab/colab_train_lerobot_pi05.py"
  echo "[DryRun] colab ssh -s ${SESSION_NAME} -- python3 -u /content/workspace/colab_train_lerobot_pi05.py ${PY_ARGS[*]}"
  echo "[DryRun] ssh <colab-proxy:${SESSION_NAME}> 'cat ${REMOTE_ARCHIVE}' > '${LOCAL_ARCHIVE}'"
  echo "[DryRun] colab log -s ${SESSION_NAME} -o ${LOCAL_LOG_NB}"
  echo "[DryRun] colab stop -s ${SESSION_NAME}"
  exit 0
fi

# 确认存在 Ed25519 SSH 密钥（colab ssh 强制要求，不接受 RSA）
if [[ ! -f "$HOME/.ssh/id_ed25519" && ! -f "$HOME/.ssh/id_ecdsa" ]]; then
  echo "[Setup] 未找到 ~/.ssh/id_ed25519，自动生成免密 Ed25519 密钥供 colab ssh 使用..."
  mkdir -p "$HOME/.ssh" && chmod 700 "$HOME/.ssh"
  ssh-keygen -t ed25519 -N "" -C "colab-cli" -f "$HOME/.ssh/id_ed25519"
fi

cleanup() {
  echo ""
  echo "[Colab] 导出会话日志并强制销毁 '${SESSION_NAME}'，防止后台空转扣 5x Ultra CU..."
  colab log -s "${SESSION_NAME}" -o "${LOCAL_LOG_NB}" >/dev/null 2>&1 || true
  colab stop -s "${SESSION_NAME}" >/dev/null 2>&1 || true
}
trap cleanup EXIT INT TERM

echo "[1/5] 校验 Colab 登录态（首次会弹出浏览器 OAuth 授权）..."
colab sessions

echo "[2/5] 申请 Colab 5x Ultra ${GPU_TYPE} 运行时 (session=${SESSION_NAME})..."
colab "${NEW_ARGS[@]}"

if [[ -n "${LOCAL_DATASET_DIR}" ]]; then
  echo "[3/5] 通过 colab ssh 隧道流式直传本地数据集 ($(du -sh "${LOCAL_DATASET_DIR}" | awk '{print $1}')) 到 Colab ${REMOTE_DATASET_ROOT}..."
  tar -cf - -C "${LOCAL_DATASET_DIR}" . | ssh "${SSH_OPTS[@]}" root@colab-runtime "mkdir -p '${REMOTE_DATASET_ROOT}' && tar -xf - -C '${REMOTE_DATASET_ROOT}'"
else
  echo "[3/5] 跳过本地上传（Colab 将直接从 Hugging Face Hub 拉取 ${DATASET_REPO_ID}）..."
fi

echo "[4/5] 上传训练脚本并通过 colab ssh 全程流式日志启动 LeRobot 原生 pi05 LoRA 训练..."
ssh "${SSH_OPTS[@]}" root@colab-runtime "mkdir -p /content/workspace && cat > /content/workspace/colab_train_lerobot_pi05.py" < train_colab/colab_train_lerobot_pi05.py

REMOTE_RUN="python3 -u /content/workspace/colab_train_lerobot_pi05.py"
for arg in "${PY_ARGS[@]}"; do
  REMOTE_RUN="${REMOTE_RUN} $(printf '%q' "${arg}")"
done
if [[ -n "${HF_TOKEN:-}" ]]; then
  REMOTE_RUN="HF_TOKEN=$(printf '%q' "${HF_TOKEN}") ${REMOTE_RUN}"
fi

colab ssh -s "${SESSION_NAME}" -- "${REMOTE_RUN}"

echo "[5/5] 通过 SSH 流式拉取最终 PyTorch LoRA 权重归档到 Mac: ${LOCAL_ARCHIVE}"
ssh "${SSH_OPTS[@]}" root@colab-runtime "cat '${REMOTE_ARCHIVE}'" > "${LOCAL_ARCHIVE}"

echo "[Done] 训练完成！权重已保存至 ${LOCAL_ARCHIVE} ($(du -sh "${LOCAL_ARCHIVE}" | awk '{print $1}'))。"
echo "下一步：上传至推理 GPU 卡 1 解压后运行 server_deploy/start_vla_server.sh 即可接真机测试 v1！"
