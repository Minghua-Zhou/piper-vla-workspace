#!/usr/bin/env bash
# ==============================================================================
# Mac 本机一键遥控 Google Colab (5x Ultra) 跑 LeRobot 原生 PyTorch π₀.₅ LoRA 微调
# 严格对齐已安装的官方 google-colab-cli (0.8.1) 参数规范：
#   - 使用 `colab run --gpu A100 --high-mem --timeout 0 --keep -s <name>` 传参执行；
#   - 训练结束后自动导出运行日志 Notebook (`colab log -o ...ipynb`) 并下载权重归档回 Mac；
#   - 无论正常退出、报错还是 Ctrl+C，EXIT trap 强制执行 `colab stop -s <name>` 防止白扣 CU！
#
# 首次使用前请先在终端完成一次浏览器 OAuth 登录：
#   export PATH="$HOME/.local/bin:$PATH"
#   colab sessions
#
# 用法示例：
#   export DATASET_REPO_ID="your_hf_user/piper_vla_v2_clean"
#   export HF_TOKEN="hf_xxxxxxxx"
#   export JOB_NAME="piper_pi05_lora_v1"
#   bash train_colab/colab_launch.sh
# ==============================================================================
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"

GPU_TYPE="${GPU_TYPE:-A100}"                      # A100 (40G/80G 跑 PEFT LoRA 最省 CU) / H100 / L4 / T4
HIGH_MEM="${HIGH_MEM:-true}"                      # Pro/Pro+/Ultra 申请高内存机型
DATASET_REPO_ID="${DATASET_REPO_ID:-}"
JOB_NAME="${JOB_NAME:-piper_pi05_lora_v1}"
STEPS="${STEPS:-15000}"
BATCH_SIZE="${BATCH_SIZE:-8}"
LORA_R="${LORA_R:-32}"
PUSH_TO_HUB_REPO="${PUSH_TO_HUB_REPO:-}"          # 可选：私有模型仓，租卡 1 可直接拉取
LOCAL_OUT_DIR="${LOCAL_OUT_DIR:-./checkpoints/${JOB_NAME}}"
SESSION_NAME="${SESSION_NAME:-piper-pi05-${JOB_NAME}}"
DRY_RUN="${DRY_RUN:-false}"

if [[ -z "${DATASET_REPO_ID}" ]]; then
  echo "[Error] 请先设置 DATASET_REPO_ID（你的 Hugging Face LeRobot v3.0 干净数据集名）"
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

RUN_ARGS=(
  run
  --gpu "${GPU_TYPE}"
  --timeout 0
  --keep
  -s "${SESSION_NAME}"
)
if [[ "${HIGH_MEM}" == "true" ]]; then
  RUN_ARGS+=(--high-mem)
fi
if [[ -n "${HF_TOKEN:-}" ]]; then
  RUN_ARGS+=(--env "HF_TOKEN=${HF_TOKEN}")
fi

SCRIPT_ARGS=(
  train_colab/colab_train_lerobot_pi05.py
  --dataset-repo-id "${DATASET_REPO_ID}"
  --job-name "${JOB_NAME}"
  --steps "${STEPS}"
  --batch-size "${BATCH_SIZE}"
  --lora-r "${LORA_R}"
  --export-archive "${REMOTE_ARCHIVE}"
)
if [[ -n "${PUSH_TO_HUB_REPO}" ]]; then
  SCRIPT_ARGS+=(--push-to-hub-repo "${PUSH_TO_HUB_REPO}")
fi

if [[ "${DRY_RUN}" == "true" ]]; then
  echo "[DryRun] colab ${RUN_ARGS[*]} ${SCRIPT_ARGS[*]}"
  echo "[DryRun] colab download -s ${SESSION_NAME} ${REMOTE_ARCHIVE} ${LOCAL_ARCHIVE}"
  echo "[DryRun] colab log -s ${SESSION_NAME} -o ${LOCAL_LOG_NB}"
  echo "[DryRun] colab stop -s ${SESSION_NAME}"
  exit 0
fi

cleanup() {
  echo ""
  echo "[Colab] 导出会话日志 Notebook 并强制销毁 '${SESSION_NAME}' 防止后台空转扣 CU..."
  colab log -s "${SESSION_NAME}" -o "${LOCAL_LOG_NB}" >/dev/null 2>&1 || true
  colab stop -s "${SESSION_NAME}" >/dev/null 2>&1 || true
}
trap cleanup EXIT INT TERM

echo "[1/3] 校验 Colab 登录态（若首次运行会自动弹出浏览器 OAuth 授权）..."
colab sessions

echo "[2/3] 申请 Colab ${GPU_TYPE} 运行时 (session=${SESSION_NAME}) 并启动 LeRobot 原生 pi05 PEFT LoRA 微调..."
colab "${RUN_ARGS[@]}" "${SCRIPT_ARGS[@]}"

echo "[3/3] 从 Colab 下载最终 PyTorch 权重归档到 Mac: ${LOCAL_ARCHIVE}"
colab download -s "${SESSION_NAME}" "${REMOTE_ARCHIVE}" "${LOCAL_ARCHIVE}"

echo "[Done] 训练权重已保存至 ${LOCAL_ARCHIVE}，日志已保存至 ${LOCAL_LOG_NB}。"
echo "下一步：上传至租用 GPU 卡 1 并运行 server_deploy/start_vla_server.sh 启动官方 lerobot-policy-server。"
