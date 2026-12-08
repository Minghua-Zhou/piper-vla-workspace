# 实验落地执行清单（v1 训完 → 真机实测 → DAgger v2 → 项目 B）

> 严格对齐你的真实数据集（`goldfish333/piper_joycon_v1`, 101 条 / 108,206 帧 / 15 Hz）与 Ubuntu ROS 2 Jazzy 宿主机真实话题（`/piper/global/image_raw`, `/piper/wrist/color/image_rect_raw`, `/piper/wrist/depth/image_rect_raw`, `/feedback/joint_states`, `/control/joint_states`）。

---

## 一、Colab 训练收尾验收（明天 `20,000` 步跑完后）

1. 查看训练日志确认结束并已 push 到 HF 私有仓 `goldfish333/piper_pi05_lora_v1`：
   ```bash
   echo "print(open('/content/workspace/piper_pi05_lora_v1_train.log').read()[-3000:])" | colab exec -s piper-pi05-piper_pi05_lora_v1
   ```
2. 去 https://huggingface.co/goldfish333/piper_pi05_lora_v1 确认已有 `adapter_model.safetensors` 与 `policy_preprocessor` 文件。
3. **立刻释放 Colab L4 实例防扣 CU**：
   ```bash
   colab stop -s piper-pi05-piper_pi05_lora_v1
   ```

---

## 二、项目 A 真机实测（`v1` 闭环 + 消融 + 录 25 条 DAgger 纠错）

### 1. 租用推理 GPU 卡 1（国内 AutoDL RTX 4090 24G，约 ¥1.8/小时即可）
推理只需 ~8–10 GB 显存，租国内 4090 延迟最低（`< 70 ms`）：
```bash
export HF_ENDPOINT=https://hf-mirror.com
export HF_TOKEN="hf_你的WriteToken"
git clone --depth 1 https://github.com/huggingface/lerobot.git ~/lerobot
cd ~/lerobot && pip install -e ".[pi,remote]" peft grpcio "av>=14.2.0,<17.0.0"

# 启动官方 LeRobot Policy Server (port 8000, 15 Hz)
HOST=0.0.0.0 PORT=8000 FPS=15 bash server_deploy/start_vla_server.sh
```

### 2. Linux 控臂宿主机（Ubuntu + ROS 2 Jazzy）
- **终端 1：建立 SSH 隧道映射 `127.0.0.1:8000` → 卡 1**：
  ```bash
  VLA_SSH="root@<AutoDL主机>" VLA_SSH_PORT=<端口> bash server_deploy/ssh_tunnels.sh
  ```
- **终端 2：启动 PiPER 驱动 + 双相机**（按你日常采数命令启动 `wrist_existing.launch.py`、`c960.launch.py` 与 PiPER CAN 节点，确认 `ros2 topic list | grep -E "piper|feedback|control"` 话题名匹配 [piper_hardware.yaml](configs/piper_hardware.yaml)）。
- **终端 3：启动轻量 ROS 2 异步 RTC 客户端（先以低速 `0.30 rad/s` 试抓 1 次确认安全！）**：
  ```bash
  python3 -m client_piper.run_inference \
    --ros2 \
    --policy-path goldfish333/piper_pi05_lora_v1 \
    --max-speed 0.30 \
    --prompt "put the blue cube into the brown container" \
    --duration 45
  ```
  验证安全无抖动后再放开默认速度 `0.45 rad/s`，依次测：
  - `put the blue cube into the brown container`（20 次，记录 ID 成功率、单次耗时、Sync vs RTC 平滑度、空抓恢复率）
  - `put the green block into the brown container`（20 次，测语言条件区分准确率与短边转腕对准）

### 3. 补录 25 条 Recovery DAgger → 训终版 `v2`
- 记录 `v1` 最常失败的姿态（偏心 1.5–2 cm / 空抓 / 半空滑落），**只录从坏状态救回来的 25 条短片段**（12 条偏心重对准 + 13 条空抓/滑落自救，原 `task` 英文指令不变）；
- 拷回 Mac 并入 `/Users/goldfish/joycon`，重跑 [merge_lerobot_v30.py](train_colab/merge_lerobot_v30.py) → `hf upload` 增量推送到 `goldfish333/piper_joycon_v2` → Colab 续训/训出最终冻结版 **`goldfish333/piper_pi05_lora_v2`**。

---

## 三、项目 B 真机评测（冻结 `v2` 权重，0 新增 VLA 数据）

1. **一次 D405 Eye-in-Hand 手眼外参标定**：标出末端到腕部相机的 `T_ee_cam`（确认 3D 反投影误差 `< 5 mm`）。
2. **双卡分卡部署**：
   - 卡 1（`port 8000`）：保持运行冻结的 `goldfish333/piper_pi05_lora_v2`；
   - 卡 2（`port 8001`，再租一张 4090）：启动 `RLinf/RPent` `components/models/sam3/server.py`（[start_sam3_server.sh](server_deploy/start_sam3_server.sh)）；
   - Linux 控臂机用 `VLA_SSH=... SAM3_SSH=... bash server_deploy/ssh_tunnels.sh` 同时打通 `8000` + `8001`。
3. **三组硬场景同台对比（纯 `v2` vs `RPent Exploration` vs `RPent Flash Mode`）**：
   - **Spatial OOD**：蓝方块/绿长方体放九宫格外远端 + `5 cm` 牛皮纸增高台；
   - **长时序多步 + 去遮挡**：红铅笔盒挡路先清障再抓蓝方块；以及蓝进棕盒 + 绿进白圆盘双物分拣；
   - **Semantic OOD + Flash Mode**：未见仿真水果零样本抓取 + 打乱桌面坐标后的 0-LLM Flash Mode 加速与 Token 对比。
