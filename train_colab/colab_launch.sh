#!/usr/bin/env bash
# ==============================================================================
# Mac 本机一键遥控 Google Colab (5x Ultra) 跑 LeRobot 原生 PyTorch π₀.₅ LoRA 微调
# 严格对齐已安装的 google-colab-cli (0.8.1)，并内置三项省时防呆机制：
#   1. 断点续用会话：若同名 session 已存活，直接复用（绝不重复申请新 VM）；
#   2. 依赖先检、数据后传 + 秒级跳过已传数据：先在 Colab 装好 lerobot + av<17 并验证
#      `lerobot-train --help` 通过后再传 4.4 GB 数据；若远端数据集已存在直接 0 秒跳过上传；
#   3. 失败保留现场不毁机：默认 `KEEP_ON_FAILURE=true`，出错时不销毁 VM 也不丢已传数据，
#      仅在训练完整成功并拉回权重后才自动 `colab stop` 防扣 CU！
#
# 用法示例：
#   LOCAL_DATASET_DIR=/Users/goldfish/joycon_merged_lerobot_v30 \
#   GPU_TYPE=L4 \
#   JOB_NAME=piper_pi05_lora_v1 \
#   caffeinate -is bash train_colab/colab_launch.sh
# ==============================================================================
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"

GPU_TYPE="${GPU_TYPE:-L4}"                        # 可选 A100 / H100 / G4 / L4
HIGH_MEM="${HIGH_MEM:-false}"                     # 默认 Standard 避免 High-RAM 503
LOCAL_DATASET_DIR="${LOCAL_DATASET_DIR:-}"        # 本机已合并的 LeRobot v3.0 目录
DATASET_REPO_ID="${DATASET_REPO_ID:-local/piper_joycon_v1}"
JOB_NAME="${JOB_NAME:-piper_pi05_lora_v1}"
STEPS="${STEPS:-20000}"
BATCH_SIZE="${BATCH_SIZE:-0}"                     # 0 = 按显存自动选 (80G->32, 40G->16, 24G L4->8)
LORA_R="${LORA_R:-0}"                             # 0 = 按显存自动选 (80G->64, <=40G->32)
SKIP_QUANTILE_AUGMENT="${SKIP_QUANTILE_AUGMENT:-true}"  # 合并集已自带 q01..q99，默认跳过冗余重算
RESUME="${RESUME:-false}"                         # 断线后可设 RESUME=true 从最近 2500 步断点续训
PUSH_TO_HUB_REPO="${PUSH_TO_HUB_REPO:-}"          # 可选：训完直推 HF 私有库
LOCAL_OUT_DIR="${LOCAL_OUT_DIR:-./checkpoints/${JOB_NAME}}"
SESSION_NAME="${SESSION_NAME:-piper-pi05-${JOB_NAME}}"
KEEP_ON_FAILURE="${KEEP_ON_FAILURE:-true}"        # 失败时默认保留实例与已上传数据！
AUTO_STOP_ON_SUCCESS="${AUTO_STOP_ON_SUCCESS:-true}"
DETACH="${DETACH:-true}"                          # 默认在 Colab 后台 setsid/nohup 独立跑，彻底免疫 Mac 代理断线！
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

PY_ARGS=(
  --dataset-repo-id "${DATASET_REPO_ID}"
  --job-name "${JOB_NAME}"
  --steps "${STEPS}"
  --batch-size "${BATCH_SIZE}"
  --lora-r "${LORA_R}"
  --export-archive "${REMOTE_ARCHIVE}"
)
if [[ -n "${LOCAL_DATASET_DIR}" ]]; then
  PY_ARGS+=(--dataset-root "${REMOTE_DATASET_ROOT}")
fi
if [[ "${SKIP_QUANTILE_AUGMENT}" == "true" ]]; then
  PY_ARGS+=(--skip-quantile-augment)
fi
if [[ "${RESUME}" == "true" ]]; then
  PY_ARGS+=(--resume)
fi
if [[ -n "${PUSH_TO_HUB_REPO}" ]]; then
  PY_ARGS+=(--push-to-hub-repo "${PUSH_TO_HUB_REPO}")
fi

NEW_ARGS=(new -s "${SESSION_NAME}" --gpu "${GPU_TYPE}")
if [[ "${HIGH_MEM}" == "true" ]]; then
  NEW_ARGS+=(--high-mem)
fi

SSH_OPTS=(
  -o "ProxyCommand=colab ssh --force --proxy-mode -s ${SESSION_NAME}"
  -o StrictHostKeyChecking=no
  -o UserKnownHostsFile=/dev/null
  -o LogLevel=ERROR
)

if [[ "${DRY_RUN}" == "true" ]]; then
  echo "[DryRun] reuse-or-create: colab ${NEW_ARGS[*]}"
  echo "[DryRun] preflight-install: lerobot[pi] + peft + av>=14.2.0,<17.0.0 && lerobot-train --help"
  if [[ -n "${LOCAL_DATASET_DIR}" ]]; then
    echo "[DryRun] skip-if-present upload: COPYFILE_DISABLE=1 tar --no-xattrs -cf - -C '${LOCAL_DATASET_DIR}' . | ssh <colab-proxy:${SESSION_NAME}> 'mkdir -p ${REMOTE_DATASET_ROOT} && tar -xf - -C ${REMOTE_DATASET_ROOT}'"
  fi
  echo "[DryRun] colab ssh -s ${SESSION_NAME} -- python3 -u /content/workspace/colab_train_lerobot_pi05.py ${PY_ARGS[*]}"
  echo "[DryRun] ssh <colab-proxy:${SESSION_NAME}> 'cat ${REMOTE_ARCHIVE}' > '${LOCAL_ARCHIVE}'"
  echo "[DryRun] on-success: colab log -s ${SESSION_NAME} -o ${LOCAL_LOG_NB} && colab stop -s ${SESSION_NAME} (KEEP_ON_FAILURE=${KEEP_ON_FAILURE})"
  exit 0
fi

# 确认存在 Ed25519 SSH 密钥（colab ssh 强制要求，不接受 RSA）
if [[ ! -f "$HOME/.ssh/id_ed25519" && ! -f "$HOME/.ssh/id_ecdsa" ]]; then
  echo "[Setup] 未找到 ~/.ssh/id_ed25519，自动生成免密 Ed25519 密钥供 colab ssh 使用..."
  mkdir -p "$HOME/.ssh" && chmod 700 "$HOME/.ssh"
  ssh-keygen -t ed25519 -N "" -C "colab-cli" -f "$HOME/.ssh/id_ed25519"
fi

TRAIN_SUCCEEDED="false"
cleanup() {
  echo ""
  colab log -s "${SESSION_NAME}" -o "${LOCAL_LOG_NB}" >/dev/null 2>&1 || true
  if [[ "${TRAIN_SUCCEEDED}" == "true" && "${AUTO_STOP_ON_SUCCESS}" == "true" ]]; then
    echo "[Colab] 训练与权重拉取已全部完成，自动释放 '${SESSION_NAME}' 防空转扣 CU..."
    colab stop -s "${SESSION_NAME}" >/dev/null 2>&1 || true
  elif [[ "${KEEP_ON_FAILURE}" == "true" ]]; then
    echo "[Colab] 已保留实例 '${SESSION_NAME}' 与远端数据（未销毁，避免重传 4.4 GB 数据）。"
    echo "        修好问题后直接重跑本脚本会自动复用该实例并跳过上传；"
    echo "        如决定不再使用，请手动释放防扣 CU：  colab stop -s ${SESSION_NAME}"
  else
    echo "[Colab] 按配置销毁实例 '${SESSION_NAME}'..."
    colab stop -s "${SESSION_NAME}" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT INT TERM

echo "[1/5] 校验 Colab 登录态并检查是否存在可复用会话 '${SESSION_NAME}'..."
colab sessions
if colab status -s "${SESSION_NAME}" >/dev/null 2>&1; then
  echo "[1/5] 检测到运行中的会话 '${SESSION_NAME}' -> 直接复用（不重开新机）！"
else
  echo "[1/5] 申请 Colab 5x Ultra ${GPU_TYPE} 运行时 (session=${SESSION_NAME})..."
  colab "${NEW_ARGS[@]}"
fi

echo "[2/5] 【依赖前置自检】检查/安装 lerobot[pi] + peft + av<17 并校验 lerobot-train 可启动..."
cat <<'PYEOF' | colab exec -s "${SESSION_NAME}" --timeout 600
import os, shutil, subprocess
print(subprocess.getoutput("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"), flush=True)
ok = (
    os.path.isdir("/content/lerobot")
    and shutil.which("lerobot-train") is not None
    and subprocess.run(["lerobot-train", "--help"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
)
if ok:
    print("[Preflight OK] 已复用到就绪的 lerobot + PyAV<17 环境，0 秒跳过重装！", flush=True)
else:
    if not os.path.isdir("/content/lerobot"):
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/huggingface/lerobot.git", "/content/lerobot"], check=True)
    subprocess.run(["pip", "install", "-q", "-e", ".[pi]", "peft", "av>=14.2.0,<17.0.0"], cwd="/content/lerobot", check=True)
    subprocess.run(["lerobot-train", "--help"], stdout=subprocess.DEVNULL, check=True)
    print("[Preflight OK] lerobot + PyAV<17 + CUDA 环境全部就绪！", flush=True)
PYEOF

if [[ -n "${LOCAL_DATASET_DIR}" ]]; then
  if colab ssh --force -s "${SESSION_NAME}" -- "test -f '${REMOTE_DATASET_ROOT}/meta/info.json' && test -f '${REMOTE_DATASET_ROOT}/data/chunk-000/file-000.parquet'" >/dev/null 2>&1; then
    echo "[3/5] 远端 '${REMOTE_DATASET_ROOT}' 数据集已完整存在 -> 0 秒跳过上传！"
  else
    echo "[3/5] 通过 colab ssh 隧道流式直传本地数据集 ($(du -sh "${LOCAL_DATASET_DIR}" | awk '{print $1}')) 到 Colab..."
    sleep 2
    COPYFILE_DISABLE=1 tar --no-xattrs -cf - -C "${LOCAL_DATASET_DIR}" . | \
      ssh "${SSH_OPTS[@]}" root@colab-runtime "mkdir -p '${REMOTE_DATASET_ROOT}' && tar -xf - -C '${REMOTE_DATASET_ROOT}'"
    echo "[3/5] 数据集传输完成！"
  fi
else
  echo "[3/5] 跳过本地上传（Colab 将直接从 Hugging Face Hub 拉取 ${DATASET_REPO_ID}）..."
fi

echo "[4/5] 上传训练驱动脚本并启动 LeRobot 原生 pi05 LoRA 训练..."
# 用 colab upload 传 8KB 脚本（不抢 SSH 槽位，避免 HTTP 429！）
colab exec -s "${SESSION_NAME}" <<< "import os; os.makedirs('/content/workspace', exist_ok=True)" >/dev/null
colab upload -s "${SESSION_NAME}" train_colab/colab_train_lerobot_pi05.py /content/workspace/colab_train_lerobot_pi05.py

REMOTE_RUN="python3 -u /content/workspace/colab_train_lerobot_pi05.py"
for arg in "${PY_ARGS[@]}"; do
  REMOTE_RUN="${REMOTE_RUN} $(printf '%q' "${arg}")"
done
if [[ -n "${HF_TOKEN:-}" ]]; then
  REMOTE_RUN="HF_TOKEN=$(printf '%q' "${HF_TOKEN}") ${REMOTE_RUN}"
fi

if [[ "${DETACH}" == "true" ]]; then
  # 通过 Colab Jupyter Kernel 直接在远端 setsid/nohup 后台拉起（零 SSH、零 429、彻底免疫本机代理断线！）
  REMOTE_LOG="/content/workspace/${JOB_NAME}_train.log"
  REMOTE_PID="/content/workspace/${JOB_NAME}_train.pid"
  cat <<'PYEOF' | colab exec -s "${SESSION_NAME}" --timeout 60 --env "REMOTE_RUN=${REMOTE_RUN}" --env "REMOTE_LOG=${REMOTE_LOG}" --env "REMOTE_PID=${REMOTE_PID}"
import os, subprocess, time
cmd = os.environ["REMOTE_RUN"]
log_path = os.environ["REMOTE_LOG"]
pid_path = os.environ["REMOTE_PID"]
os.makedirs("/content/workspace", exist_ok=True)
with open(log_path, "wb") as lf:
    proc = subprocess.Popen(
        ["bash", "-lc", cmd],
        stdin=subprocess.DEVNULL,
        stdout=lf,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
with open(pid_path, "w") as pf:
    pf.write(str(proc.pid))
time.sleep(5)
print(f"[Detached OK] Colab 后台训练已启动！PID={proc.pid} | alive={proc.poll() is None}")
with open(log_path, "r", errors="replace") as f:
    print(f.read()[-1500:])
PYEOF
  echo ""
  echo "=================================================================="
  echo "[Detached] 训练已在 Colab 机房独立后台运行，彻底不受本机代理/休眠影响！"
  echo "  • 随时看最新训练日志 & GPU 利用率："
  echo "      echo \"import subprocess; print(subprocess.getoutput('nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader')); print(open('${REMOTE_LOG}').read()[-2500:])\" | colab exec -s ${SESSION_NAME}"
  echo "  • 或直接在浏览器打开这台运行中的 Colab："
  echo "      colab url -s ${SESSION_NAME} --open"
  echo "  • 训完权重会自动推送到 HF (${PUSH_TO_HUB_REPO:-未设})，确认完成后记得手动停机防扣 CU："
  echo "      colab stop -s ${SESSION_NAME}"
  echo "=================================================================="
  # 后台模式不能在退出脚本时自动销毁刚拉起的机器
  KEEP_ON_FAILURE="true"
  AUTO_STOP_ON_SUCCESS="false"
  exit 0
fi

colab ssh --force -s "${SESSION_NAME}" -- "${REMOTE_RUN}"

echo "[5/5] 通过 SSH 流式拉取最终 PyTorch LoRA 权重归档到 Mac: ${LOCAL_ARCHIVE}"
sleep 2
ssh "${SSH_OPTS[@]}" root@colab-runtime "cat '${REMOTE_ARCHIVE}'" > "${LOCAL_ARCHIVE}"
TRAIN_SUCCEEDED="true"

echo "[Done] 训练完成！权重已保存至 ${LOCAL_ARCHIVE} ($(du -sh "${LOCAL_ARCHIVE}" | awk '{print $1}'))。"
echo "下一步：上传至推理 GPU 卡 1 解压后运行 server_deploy/start_vla_server.sh 即可接真机测试 v1！"
