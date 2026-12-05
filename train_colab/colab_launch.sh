#!/usr/bin/env bash
# ==============================================================================
# Mac 本机一键遥控 Google Colab (5x Ultra) 跑 LeRobot 原生 PyTorch π₀.₅ LoRA 微调
# 跑完自动下载权重归档回 Mac，并在退出时强制销毁 Colab 实例防止白扣 CU！
#
# 用法示例：
#   export DATASET_REPO_ID="your_hf_user/piper_vla_v2"
#   export HF_TOKEN="hf_xxxxxxxx"
#   export JOB_NAME="piper_pi05_lora_v1"
#   bash train_colab/colab_launch.sh
# ==============================================================================
set -euo pipefail

GPU_TYPE="${GPU_TYPE:-A100}"                      # A100 (40G 跑 PEFT LoRA 最省 CU) / H100
DATASET_REPO_ID="${DATASET_REPO_ID:-}"
JOB_NAME="${JOB_NAME:-piper_pi05_lora_v1}"
STEPS="${STEPS:-15000}"
BATCH_SIZE="${BATCH_SIZE:-8}"
LORA_R="${LORA_R:-32}"
PUSH_TO_HUB_REPO="${PUSH_TO_HUB_REPO:-}"          # 可选：私有模型仓，租卡 1 可直接拉取
LOCAL_OUT_DIR="${LOCAL_OUT_DIR:-./checkpoints/${JOB_NAME}}"
SESSION_NAME="${SESSION_NAME:-piper-pi05-${JOB_NAME}}"

if [[ -z "${DATASET_REPO_ID}" ]]; then
  echo "[Error] 请先设置 DATASET_REPO_ID（你的 Hugging Face LeRobot v3.0 数据集名）"
  exit 1
fi

if ! command -v colab >/dev/null 2>&1; then
  echo "[Error] 未检测到 google-colab-cli。请先在本机终端运行：bash scripts/setup_mac_dev.sh"
  exit 1
fi

cleanup() {
  echo ""
  echo "[Colab] 正在自动销毁会话 '${SESSION_NAME}'，防止后台空转消耗 5x Ultra Compute Units..."
  colab stop -s "${SESSION_NAME}" >/dev/null 2>&1 || true
}
trap cleanup EXIT

echo "[1/5] 申请 Colab ${GPU_TYPE} 运行时 (session=${SESSION_NAME})..."
colab new --gpu "${GPU_TYPE}" --name "${SESSION_NAME}"

echo "[2/5] 上传 LeRobot pi05 训练驱动脚本..."
colab upload train_colab/colab_train_lerobot_pi05.py /content/workspace/colab_train_lerobot_pi05.py -s "${SESSION_NAME}"

echo "[3/5] 在 Colab GPU 上启动 q01/q99 统计补全 + LeRobot 原生 pi05 PEFT LoRA 微调..."
REMOTE_CMD="python3 /content/workspace/colab_train_lerobot_pi05.py \
  --dataset-repo-id '${DATASET_REPO_ID}' \
  --job-name '${JOB_NAME}' \
  --steps '${STEPS}' \
  --batch-size '${BATCH_SIZE}' \
  --lora-r '${LORA_R}' \
  --export-archive '/content/workspace/${JOB_NAME}_final.tar.gz'"

if [[ -n "${PUSH_TO_HUB_REPO}" ]]; then
  REMOTE_CMD="${REMOTE_CMD} --push-to-hub-repo '${PUSH_TO_HUB_REPO}'"
fi
if [[ -n "${HF_TOKEN:-}" ]]; then
  REMOTE_CMD="HF_TOKEN='${HF_TOKEN}' ${REMOTE_CMD}"
fi

colab exec -s "${SESSION_NAME}" -- "${REMOTE_CMD}"

echo "[4/5] 从 Colab 拉取最终 PyTorch 权重归档到 Mac: ${LOCAL_OUT_DIR}/"
mkdir -p "${LOCAL_OUT_DIR}"
colab download "/content/workspace/${JOB_NAME}_final.tar.gz" "${LOCAL_OUT_DIR}/${JOB_NAME}_final.tar.gz" -s "${SESSION_NAME}"

echo "[5/5] 完成！下一步传至租卡 1 并执行 server_deploy/start_vla_server.sh 启动推理。"
