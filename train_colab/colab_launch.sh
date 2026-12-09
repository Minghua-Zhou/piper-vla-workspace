#!/usr/bin/env bash
# ==============================================================================
# Mac 本机一键遥控 Google Colab (5x Ultra) 跑 LeRobot 原生 PyTorch π₀.₅ LoRA 微调
# 严格对齐已安装的 google-colab-cli (0.8.1) 与官方 Activity-Based Liveness 机制：
#   1. 内核前台同步执行（绝不 Popen 脱壳）：让 Colab Jupyter Kernel 全程保持 BUSY，
#      彻底杜绝「Kernel 变 IDLE 后 40 分钟被 Google 闲置回收」的问题；
#   2. 零 SSH + 代理闪断自动无缝转 HTTP 监控：即使 Mac 本地代理闪断导致 `colab exec`
#      WebSocket 断连，远端 BUSY Kernel 仍会继续在 Google 机房跑完；本脚本自动切到
#      纯 HTTP `colab download` 轮询 3 KB 状态快照（自动刷新 token，不阻塞 Kernel）；
#   3. GPU 自动择优（AUTO = 先试 A100，无货秒退 L4）+ 每 2500 步自动镜像备份到 HF 私有仓；
#   4. 断点续用会话 + 失败保留现场（KEEP_ON_FAILURE=true），仅完整成功后自动 `colab stop`。
#
# 用法示例：
#   HF_TOKEN="hf_你的WriteToken" \
#   DATASET_REPO_ID="goldfish333/piper_joycon_v1" \
#   PUSH_TO_HUB_REPO="goldfish333/piper_pi05_lora_v1" \
#   GPU_TYPE=AUTO \
#   JOB_NAME=piper_pi05_lora_v1 \
#   caffeinate -is bash train_colab/colab_launch.sh
# ==============================================================================
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"

GPU_TYPE="${GPU_TYPE:-AUTO}"                      # AUTO(先试A100再退L4) / A100 / H100 / L4 / G4
HIGH_MEM="${HIGH_MEM:-false}"                     # 默认 Standard 避免 High-RAM 503
LOCAL_DATASET_DIR="${LOCAL_DATASET_DIR:-}"        # 可选：本机目录（推荐已上传 HF 则留空）
DATASET_REPO_ID="${DATASET_REPO_ID:-local/piper_joycon_v1}"
PRETRAINED_PATH="${PRETRAINED_PATH:-lerobot/pi05_base}"
PRETRAINED_SUBFOLDER="${PRETRAINED_SUBFOLDER:-}"  # 如 checkpoints/017500，从已备份 LoRA 续训！
STEP_OFFSET="${STEP_OFFSET:-0}"                   # 续训里程碑编号偏移（如 17500 -> 020000）
OPTIMIZER_LR="${OPTIMIZER_LR:-0}"                 # 0 = 使用 PI05Config 默认 lr
WARMUP_STEPS="${WARMUP_STEPS:--1}"                # -1 = 使用默认 warmup
DECAY_STEPS="${DECAY_STEPS:--1}"                  # -1 = 使用默认 decay_steps
DECAY_LR="${DECAY_LR:-0}"                         # 0 = 使用默认 decay_lr
JOB_NAME="${JOB_NAME:-piper_pi05_lora_v1}"
STEPS="${STEPS:-20000}"
SAVE_FREQ="${SAVE_FREQ:-2500}"
BATCH_SIZE="${BATCH_SIZE:-0}"                     # 0 = 按显存自动选 (80G->32, 40G->16, 24G L4->8)
LORA_R="${LORA_R:-0}"                             # 0 = 按显存自动选 (80G->64, <=40G->32)
SKIP_QUANTILE_AUGMENT="${SKIP_QUANTILE_AUGMENT:-true}"
RESUME="${RESUME:-false}"
PUSH_TO_HUB_REPO="${PUSH_TO_HUB_REPO:-}"          # 强烈建议设置：每 2500 步与最终模型直推 HF 私有仓
LOCAL_OUT_DIR="${LOCAL_OUT_DIR:-./checkpoints/${JOB_NAME}}"
SESSION_NAME="${SESSION_NAME:-piper-pi05-${JOB_NAME}}"
KEEP_ON_FAILURE="${KEEP_ON_FAILURE:-true}"
AUTO_STOP_ON_SUCCESS="${AUTO_STOP_ON_SUCCESS:-true}"
POLL_INTERVAL_S="${POLL_INTERVAL_S:-60}"
DRY_RUN="${DRY_RUN:-false}"

if [[ -z "${LOCAL_DATASET_DIR}" && "${DATASET_REPO_ID}" == "local/piper_joycon_v1" ]]; then
  echo "[Error] 请指定 LOCAL_DATASET_DIR 或 DATASET_REPO_ID（如 goldfish333/piper_joycon_v1）"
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
REMOTE_LOG="/content/workspace/${JOB_NAME}_train.log"
REMOTE_STATUS="/content/workspace/${JOB_NAME}_status.txt"
LOCAL_ARCHIVE="${LOCAL_OUT_DIR}/${JOB_NAME}_final.tar.gz"
LOCAL_STATUS="${LOCAL_OUT_DIR}/${JOB_NAME}_status.txt"
LOCAL_LOG_NB="${LOCAL_OUT_DIR}/${JOB_NAME}_colab_log.ipynb"
REMOTE_DATASET_ROOT="/content/datasets/piper_joycon_v1"

PY_ARGS=(
  --dataset-repo-id "${DATASET_REPO_ID}"
  --pretrained-path "${PRETRAINED_PATH}"
  --job-name "${JOB_NAME}"
  --steps "${STEPS}"
  --save-freq "${SAVE_FREQ}"
  --batch-size "${BATCH_SIZE}"
  --lora-r "${LORA_R}"
  --export-archive "${REMOTE_ARCHIVE}"
)
if [[ -n "${PRETRAINED_SUBFOLDER}" ]]; then
  PY_ARGS+=(--pretrained-subfolder "${PRETRAINED_SUBFOLDER}")
fi
if [[ "${STEP_OFFSET}" != "0" ]]; then
  PY_ARGS+=(--step-offset "${STEP_OFFSET}")
fi
if [[ "${OPTIMIZER_LR}" != "0" ]]; then
  PY_ARGS+=(--optimizer-lr "${OPTIMIZER_LR}")
fi
if [[ "${WARMUP_STEPS}" != "-1" ]]; then
  PY_ARGS+=(--warmup-steps "${WARMUP_STEPS}")
fi
if [[ "${DECAY_STEPS}" != "-1" ]]; then
  PY_ARGS+=(--decay-steps "${DECAY_STEPS}")
fi
if [[ "${DECAY_LR}" != "0" ]]; then
  PY_ARGS+=(--decay-lr "${DECAY_LR}")
fi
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

if [[ "${DRY_RUN}" == "true" ]]; then
  if [[ "${GPU_TYPE}" == "AUTO" ]]; then
    echo "[DryRun] reuse-or-create: colab new -s ${SESSION_NAME} --gpu A100 (fallback --gpu L4)"
  else
    echo "[DryRun] reuse-or-create: colab new -s ${SESSION_NAME} --gpu ${GPU_TYPE}"
  fi
  echo "[DryRun] preflight-install: lerobot[pi] + peft + av>=14.2.0,<17.0.0 && lerobot-train --help"
  if [[ -n "${LOCAL_DATASET_DIR}" ]]; then
    echo "[DryRun] skip-if-present upload: COPYFILE_DISABLE=1 tar --no-xattrs -cf - -C '${LOCAL_DATASET_DIR}' . | ssh <colab-proxy:${SESSION_NAME}> 'mkdir -p ${REMOTE_DATASET_ROOT} && tar -xf - -C ${REMOTE_DATASET_ROOT}'"
  fi
  echo "[DryRun] kernel-foreground (BUSY liveness): colab exec -s ${SESSION_NAME} --timeout 0 -> python3 -u /content/workspace/colab_train_lerobot_pi05.py ${PY_ARGS[*]}"
  echo "[DryRun] proxy-drop fallback monitor: colab download -s ${SESSION_NAME} ${REMOTE_STATUS} ${LOCAL_STATUS}"
  echo "[DryRun] on-success: colab log -s ${SESSION_NAME} -o ${LOCAL_LOG_NB} && colab stop -s ${SESSION_NAME} (KEEP_ON_FAILURE=${KEEP_ON_FAILURE})"
  exit 0
fi

TRAIN_SUCCEEDED="false"
cleanup() {
  echo ""
  colab log -s "${SESSION_NAME}" -o "${LOCAL_LOG_NB}" >/dev/null 2>&1 || true
  if [[ "${TRAIN_SUCCEEDED}" == "true" && "${AUTO_STOP_ON_SUCCESS}" == "true" ]]; then
    echo "[Colab] 训练已完成并确认归档/推送，自动释放 '${SESSION_NAME}' 防空转扣 CU..."
    colab stop -s "${SESSION_NAME}" >/dev/null 2>&1 || true
  elif [[ "${KEEP_ON_FAILURE}" == "true" ]]; then
    echo "[Colab] 已保留实例 '${SESSION_NAME}'（远端 Kernel 可能仍在 BUSY 运行中，未销毁）。"
    echo "        随时用纯 HTTP 查看 3KB 实时进度（不阻塞 Kernel）："
    echo "          colab download -s ${SESSION_NAME} ${REMOTE_STATUS} /tmp/colab_status.txt && cat /tmp/colab_status.txt"
    echo "        确认结束或放弃时手动释放防扣 CU："
    echo "          colab stop -s ${SESSION_NAME}"
  else
    echo "[Colab] 按配置销毁实例 '${SESSION_NAME}'..."
    colab stop -s "${SESSION_NAME}" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT INT TERM

allocate_session() {
  local candidates=()
  if [[ "${GPU_TYPE}" == "AUTO" ]]; then
    candidates=("A100" "L4")
  else
    candidates=("${GPU_TYPE}")
  fi

  local g
  for g in "${candidates[@]}"; do
    local new_args=(new -s "${SESSION_NAME}" --gpu "${g}")
    if [[ "${HIGH_MEM}" == "true" ]]; then
      new_args+=(--high-mem)
    fi
    echo "[1/5] 尝试申请 Colab 5x Ultra ${g} 运行时 (session=${SESSION_NAME})..."
    if colab "${new_args[@]}"; then
      echo "[1/5] 成功分配 ${g} 运行时！"
      return 0
    fi
    echo "[1/5] ${g} 暂不可用，尝试下一个候选 GPU..."
  done
  echo "[Error] 所有候选 GPU (${candidates[*]}) 均申请失败，请稍后重试或运行 colab sessions 检查配额。"
  return 1
}

echo "[1/5] 校验 Colab 登录态并检查是否存在可复用会话 '${SESSION_NAME}'..."
colab sessions
if colab status -s "${SESSION_NAME}" >/dev/null 2>&1; then
  echo "[1/5] 检测到运行中的会话 '${SESSION_NAME}' -> 直接复用（不重开新机）！"
else
  allocate_session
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
  if [[ ! -f "$HOME/.ssh/id_ed25519" && ! -f "$HOME/.ssh/id_ecdsa" ]]; then
    mkdir -p "$HOME/.ssh" && chmod 700 "$HOME/.ssh"
    ssh-keygen -t ed25519 -N "" -C "colab-cli" -f "$HOME/.ssh/id_ed25519"
  fi
  SSH_OPTS=(
    -o "ProxyCommand=colab ssh --force --proxy-mode -s ${SESSION_NAME}"
    -o StrictHostKeyChecking=no
    -o UserKnownHostsFile=/dev/null
    -o LogLevel=ERROR
  )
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

echo "[4/5] 上传训练脚本并在 Jupyter Kernel 前台同步运行（全程 BUSY 保活，绝不触发闲置回收）..."
colab exec -s "${SESSION_NAME}" <<< "import os; os.makedirs('/content/workspace', exist_ok=True)" >/dev/null
colab upload -s "${SESSION_NAME}" train_colab/colab_train_lerobot_pi05.py /content/workspace/colab_train_lerobot_pi05.py

REMOTE_RUN="python3 -u /content/workspace/colab_train_lerobot_pi05.py"
for arg in "${PY_ARGS[@]}"; do
  REMOTE_RUN="${REMOTE_RUN} $(printf '%q' "${arg}")"
done
if [[ -n "${HF_TOKEN:-}" ]]; then
  REMOTE_RUN="HF_TOKEN=$(printf '%q' "${HF_TOKEN}") ${REMOTE_RUN}"
fi

echo "  • 随时在另一终端用纯 HTTP 查 3KB 进度（不阻塞 Kernel）："
echo "      colab download -s ${SESSION_NAME} ${REMOTE_STATUS} /tmp/colab_status.txt && cat /tmp/colab_status.txt"
echo ""

EXEC_RC=0
cat <<'PYEOF' | colab exec -s "${SESSION_NAME}" --timeout 0 \
  --env "REMOTE_RUN=${REMOTE_RUN}" \
  --env "REMOTE_LOG=${REMOTE_LOG}" \
  --env "REMOTE_STATUS=${REMOTE_STATUS}" || EXEC_RC=$?
import datetime
import os
import subprocess
import sys
import threading
import time

cmd = os.environ["REMOTE_RUN"]
log_path = os.environ["REMOTE_LOG"]
status_path = os.environ["REMOTE_STATUS"]
os.makedirs("/content/workspace", exist_ok=True)

state = {"status": "RUNNING", "rc": None}
stop_evt = threading.Event()


def write_status() -> None:
    gpu = subprocess.getoutput(
        "nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader"
    ).strip()
    tail_lines = []
    if os.path.exists(log_path):
        try:
            with open(log_path, "rb") as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                f.seek(max(0, size - 16384))
                raw = f.read().decode("utf-8", errors="replace")
            cleaned = [ln.strip() for ln in raw.replace("\r", "\n").splitlines() if ln.strip()]
            tail_lines = cleaned[-30:]
        except Exception as exc:
            tail_lines = [f"<log read err: {exc}>"]
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    body = (
        f"STATE={state['status']}\n"
        f"RC={state['rc']}\n"
        f"UPDATED={ts}\n"
        f"GPU={gpu}\n"
        f"--- LAST LINES ---\n"
        + "\n".join(tail_lines)
        + "\n"
    )
    tmp = status_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as sf:
        sf.write(body)
    os.replace(tmp, status_path)


def status_loop() -> None:
    while not stop_evt.is_set():
        try:
            write_status()
        except Exception:
            pass
        stop_evt.wait(15.0)


monitor = threading.Thread(target=status_loop, daemon=True)
monitor.start()

rc = 1
try:
    with open(log_path, "wb") as lf:
        proc = subprocess.Popen(
            ["bash", "-lc", cmd],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
        )
        assert proc.stdout is not None
        fd = proc.stdout.fileno()
        last_print = 0.0
        buf = b""
        while True:
            chunk = os.read(fd, 4096)
            if not chunk:
                break
            lf.write(chunk)
            lf.flush()
            buf += chunk
            # Print clean newline/CR-delimited updates to kernel stdout (keeps WS warm without flooding)
            if b"\n" in buf or b"\r" in buf:
                parts = buf.replace(b"\r", b"\n").split(b"\n")
                buf = parts[-1]
                now = time.monotonic()
                for line_b in parts[:-1]:
                    line = line_b.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    is_progress = ("Training:" in line) or ("Fetching " in line) or ("it/s" in line) or ("s/step" in line)
                    if (not is_progress) or (now - last_print >= 10.0):
                        print(line, flush=True)
                        last_print = now
        if buf.strip():
            print(buf.decode("utf-8", errors="replace").strip(), flush=True)
        rc = proc.wait()
finally:
    state["rc"] = rc
    state["status"] = "DONE" if rc == 0 else "FAILED"
    stop_evt.set()
    monitor.join(timeout=5.0)
    write_status()

if rc != 0:
    sys.exit(rc)
PYEOF

if [[ "${EXEC_RC}" -ne 0 ]]; then
  echo ""
  echo "[Reconnect] colab exec WebSocket 中断或返回码=${EXEC_RC}。"
  echo "            注意：Colab 远端 BUSY Kernel 不会因本地代理断线而中止！"
  echo "            自动切换为纯 HTTP 状态轮询模式（每 ${POLL_INTERVAL_S}s 拉一次 3KB 快照并刷新 token）..."
  CONSEC_FAIL=0
  while true; do
    if colab download -s "${SESSION_NAME}" "${REMOTE_STATUS}" "${LOCAL_STATUS}" >/dev/null 2>&1; then
      CONSEC_FAIL=0
      CUR_STATE=$(grep -m1 '^STATE=' "${LOCAL_STATUS}" | cut -d= -f2 || echo "UNKNOWN")
      CUR_GPU=$(grep -m1 '^GPU=' "${LOCAL_STATUS}" | cut -d= -f2 || echo "")
      LAST_LINE=$(tail -n 1 "${LOCAL_STATUS}" || echo "")
      echo "[HTTP Watch $(date '+%H:%M:%S')] STATE=${CUR_STATE} | GPU=${CUR_GPU}"
      echo "    ${LAST_LINE}"
      if [[ "${CUR_STATE}" == "DONE" ]]; then
        echo "[HTTP Watch] 远端 Kernel 训练已成功完成 (STATE=DONE)！"
        break
      elif [[ "${CUR_STATE}" == "FAILED" ]]; then
        echo "[Error] 远端训练报错退出 (STATE=FAILED)，最新日志如下："
        cat "${LOCAL_STATUS}"
        exit 1
      fi
    else
      CONSEC_FAIL=$((CONSEC_FAIL + 1))
      echo "[HTTP WatchWarn] 拉取状态失败 (${CONSEC_FAIL}/5)，检查代理或会话..."
      if (( CONSEC_FAIL >= 5 )); then
        echo "[Error] 连续 5 次拉取状态失败，请运行 colab sessions 确认实例状态。"
        exit 1
      fi
      sleep 15
      continue
    fi
    sleep "${POLL_INTERVAL_S}"
  done
fi

if [[ -z "${PUSH_TO_HUB_REPO}" ]]; then
  echo "[5/5] 通过 HTTP 拉取最终 PyTorch LoRA 权重归档到 Mac: ${LOCAL_ARCHIVE}"
  colab download -s "${SESSION_NAME}" "${REMOTE_ARCHIVE}" "${LOCAL_ARCHIVE}"
else
  echo "[5/5] 权重已自动推送至 Hugging Face 私有仓 (${PUSH_TO_HUB_REPO})，跳过大文件回传 Mac！"
fi

TRAIN_SUCCEEDED="true"
echo "[Done] 训练完成！可在 https://huggingface.co/${PUSH_TO_HUB_REPO:-} 验证 adapter_model.safetensors。"
