# 实验落地执行清单（v1 训完 → 真机零报错上线 → DAgger v2 → 项目 B）

> 已严格对齐你的真实数据集（`goldfish333/piper_joycon_v1`, 101 条 / 108,206 帧 / 15 Hz）与 Ubuntu ROS 2 Jazzy 宿主机实测日志话题（`/piper/global/image_raw`, `/piper/wrist/color/image_raw`, `/piper/wrist/depth/image_rect_raw`, `/feedback/joint_states`, `/feedback/tcp_pose`, `/control/joint_states`）。

---

## 一、Colab `v1` 训练验收（`20,000` 步跑完后）

1. 如果 Mac 终端一直开着，`colab_launch.sh` 会在训练结束推完 HF 后 **1 秒内自动执行 `colab stop`**。
2. 顺手跑两项确认：
   - 去 https://huggingface.co/goldfish333/piper_pi05_lora_v1 确认根目录已有 `adapter_model.safetensors`、`adapter_config.json` 与 `policy_preprocessor` 文件（同时 `checkpoints/002500..020000` 也有自动备份）。
   - 终端跑 `colab sessions` 确认 0 个残留 GPU 实例在扣 CU。

---

## 二、一键打包同步代码（< 200 KB，0 冗余文件）

在 Mac 上执行：
```bash
bash scripts/pack_for_deploy.sh
```
会生成 `outputs/piper_vla_deploy.tar.gz`，按终端提示的 `scp` 命令同时传一份到 **Ubuntu 控臂机** 和 **租卡 1（以及项目 B 租卡 2）** 并解压到 `~/piper-vla-workspace`。

---

## 三、项目 A 真机实测（`v1` 闭环 + Sync vs RTC 消融 + 录 25 条 DAgger 纠错）

### 1. 租用推理 GPU 卡 1（国内 AutoDL RTX 4090 24G，约 ¥1.8/小时）
推理仅占 ~8–10 GB 显存，国内 4090 延迟最低（`< 70 ms`），**且 Ubuntu 控臂机完全免装 PyTorch / LeRobot / gRPC**：
```bash
export HF_ENDPOINT=https://hf-mirror.com
export HF_TOKEN="hf_你的Token"
git clone --depth 1 https://github.com/huggingface/lerobot.git ~/lerobot
cd ~/lerobot && pip install -e ".[pi]" peft Pillow "av>=14.2.0,<17.0.0"

# 在解压好的 ~/piper-vla-workspace 里启动 Card 1 官方 PyTorch pi05 + LoRA + RTC 服务端
cd ~/piper-vla-workspace
POLICY_PATH="goldfish333/piper_pi05_lora_v1" \
PORT=8000 RTC_ENABLED=true \
bash server_deploy/start_vla_server.sh
```
*(启动时会自动跑 1 次 Warmup 推理并合并 LoRA 权重，看到 `Warmup OK` + `Listening on http://0.0.0.0:8000` 即就绪！)*

### 2. Ubuntu + ROS 2 Jazzy 控臂宿主机
- **终端 1：建立 SSH 隧道（映射 `127.0.0.1:8000` → 卡 1）**：
  ```bash
  cd ~/piper-vla-workspace
  VLA_SSH="root@<AutoDL主机>" VLA_SSH_PORT=<端口> bash server_deploy/ssh_tunnels.sh
  ```
- **终端 2：启动 PiPER CAN 驱动 + 双相机**（按你日常采数命令启动 `agx_arm_ros`、`c960.launch.py`、`wrist_existing.launch.py`）。
- **终端 3：先跑 100% 只读上线前体检（零动臂，先排清所有话题/QoS/图像/网络延迟问题！）**：
  ```bash
  source /opt/ros/jazzy/setup.bash
  cd ~/piper-vla-workspace
  python3 -m client_piper.preflight_check --config configs/piper_hardware.yaml
  ```
  看到 **`ALL 6 CHECKS PASSED!`** 后再动臂！
- **终端 3：首次上臂先以低速 `0.30 rad/s` 试抓 1 次确认安全**：
  ```bash
  python3 -m client_piper.run_inference \
    --ros2 \
    --max-speed 0.30 \
    --prompt "put the blue cube into the brown container" \
    --duration 45
  ```
- 确认丝滑安全后，放开默认速度 `0.45 rad/s` 做正式评测与消融：
  - **RTC 闭环组（默认）**：蓝方块 20 次 + 绿长方体（`"put the green block into the brown container"`）20 次；
  - **Sync 对照组（关 RTC）**：加一个 `--no-rtc` 参数即同台跑完 Sync vs RTC 消融（对比耗时、急停抖动与成功率）！

### 3. 补录 25 条 Recovery DAgger → 训终版冻结权重 `v2`
- 记录 `v1` 最常失手的坏状态（偏心 1.5–2 cm / 空抓 / 半空滑落），**只录从坏状态救回来的 25 条短片段**（12 条偏心重对准 + 13 条空抓/滑落自救，英文指令不变）；
- 拷回 Mac 并入 `/Users/goldfish/joycon`，重跑 `merge_lerobot_v30.py` → `hf upload` 推送到 `goldfish333/piper_joycon_v2` → Colab 训出终版冻结权重 **`goldfish333/piper_pi05_lora_v2`**（新版脚本训完推完 HF 会自动触发 `colab.runtime.unassign()` 0 秒自停）。

---

## 四、项目 B 真机评测（冻结 `v2` 权重，0 新增 VLA 数据）

### 1. 租用推理 GPU 卡 2（再租一台 4090，跑 Meta SAM 3，端口 `8001`）
```bash
pip install git+https://github.com/facebookresearch/sam3.git Pillow modelscope
modelscope download --model facebook/sam3 sam3.pt --local_dir ~/checkpoints/sam3

cd ~/piper-vla-workspace
SAM3_CHECKPOINT_PATH="$HOME/checkpoints/sam3/sam3.pt" \
PORT=8001 bash server_deploy/start_sam3_server.sh
```
*(卡 1 同时保持运行冻结版 `POLICY_PATH="goldfish333/piper_pi05_lora_v2"`)*

### 2. Ubuntu 控臂宿主机打通双卡隧道 + 完整项目 B 只读体检
```bash
# 终端 1：双卡 SSH 隧道（8000 + 8001）
VLA_SSH="root@<卡1主机>" VLA_SSH_PORT=<端口1> \
SAM3_SSH="root@<卡2主机>" SAM3_SSH_PORT=<端口2> \
bash server_deploy/ssh_tunnels.sh

# 终端 3：项目 B 完整只读体检（直接接你已标定好的手眼外参文件 + 验证 3D 反投影 + 验证 SAM 3）
python3 -m client_piper.preflight_check \
  --config configs/piper_hardware.yaml \
  --calibration-json /path/to/depth/calibration/*.json \
  --handeye-file /path/to/你的手眼外参.json \
  --check-sam3 --sam3-prompt "blue cube"
```
*(注：如果你的手眼标定外参标的是 `T_ee_wrist_link` 而不是 `T_ee_color_optical`，加上 `--compose-optical-tf` 即可自动乘上 D405 光学系旋转，体检脚本会直接打印中心点在 `base_link` 的米制坐标供你一眼核对！)*

### 3. 三组硬场景真机评测（纯 `v2` vs `RPent Exploration` vs `RPent Flash Mode`）
- **Spatial OOD**：蓝方块/绿长方体放九宫格外远端 + `5 cm` 增高台（`segment -> back_project -> stage_above -> pi0_pick -> move_to -> release`）；
- **多步遮挡清理（`push_aside`）与双物分拣**：红铅笔盒挡住蓝方块时先 `push_aside` 推开再抓蓝进棕盒；以及蓝进棕盒 + 绿进白圆盘；
- **Semantic OOD + 0-LLM Flash Mode**：未见仿真水果零样本抓取 + 打乱桌面坐标后的 0-LLM Flash Mode 加速与 Token 对比。
