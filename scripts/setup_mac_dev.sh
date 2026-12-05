#!/usr/bin/env bash
# ==============================================================================
# Mac 本机开发环境一键初始化脚本（需在可访问外网/代理正常的本机终端运行）
# 安装：uv + Python 3.11 虚拟环境 + MuJoCo + google-colab-cli + 官方 Menagerie agilex_piper 模型
# ==============================================================================
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "${ROOT_DIR}"

echo "[1/4] 检查并安装 uv..."
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

echo "[2/4] 安装 Google 官方 Colab CLI (google-colab-cli)..."
uv tool install google-colab-cli || true

echo "[3/4] 创建 Mac 本地 Python 3.11 + MuJoCo Pipeline 验证环境 (.venv)..."
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python \
  mujoco numpy pyyaml pytest imageio imageio-ffmpeg pillow

echo "[4/4] 稀疏拉取 Google DeepMind 官方 MuJoCo Menagerie agilex_piper 模型..."
mkdir -p third_party
if [[ ! -d third_party/mujoco_menagerie/agilex_piper ]]; then
  git clone --depth 1 --filter=blob:none --sparse \
    https://github.com/google-deepmind/mujoco_menagerie.git \
    third_party/mujoco_menagerie
  (cd third_party/mujoco_menagerie && git sparse-checkout set agilex_piper)
fi

echo ""
echo "============================================================"
echo "Mac 本地开发环境初始化完成！若终端提示 command not found: colab，请先执行："
echo '  echo '\''export PATH="$HOME/.local/bin:$PATH"'\'' >> ~/.zshrc && source ~/.zshrc'
echo ""
echo "接下来你可以直接运行："
echo "  1) 登录 5x Ultra Colab 账号：  colab auth login"
echo "  2) 跑全部本地单元测试：        .venv/bin/python -m unittest discover -s tests -v"
echo "  3) 跑 MuJoCo 项目 A 全链路：   .venv/bin/python -m sim_mujoco.verify_project_a_pipeline"
echo "  4) 跑 MuJoCo 项目 B 全链路：   .venv/bin/python -m sim_mujoco.verify_project_b_pipeline"
echo "============================================================"
