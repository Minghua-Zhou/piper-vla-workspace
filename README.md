# PiPER VLA Workspace（LeRobot 原生 PyTorch π₀.₅ + RPent / Harness VLA）

严格锁定的单臂松灵 PiPER 全栈 PyTorch 工程仓库，已 100% 对齐真实采集的 **LeRobot v3.0 (15 Hz)** 数据契约与 **Ubuntu + ROS 2 Jazzy** 宿主机接口：

- **底座模型与训练**：`lerobot/pi05_base` + 官方 `huggingface/lerobot` 原生 `pi05` + **PEFT LoRA** + `bfloat16` + `q01/q99` 分位数归一化（Mac 通过 `google-colab-cli 0.8.1` 遥控 Google Colab 5x Ultra A100 训练）。
- **租用双卡分卡部署**：
  - **GPU 卡 1 (`port 8000`)**：官方 `lerobot-policy-server` (gRPC) 运行微调后的 PyTorch `pi05` + 官方 **RTC（Real-Time Chunking）**。
  - **GPU 卡 2 (`port 8001`，项目 B)**：`RLinf/RPent` `components/models/sam3/server.py` 开放词汇分割与 3D 定位服务。
- **Linux 控臂机（Ubuntu + ROS 2 Jazzy）**：通过 `ROS2DualCameraRig` 无 USB 冲突订阅 `/global_cam/image_raw` 与 `/wrist_cam/color/image_raw`（不依赖 `cv_bridge`），经安全限速（`<= 0.45 rad/s`）、防积分饱和跟踪护栏、余弦归位与空抓恢复状态机后，发布绝对 `[joint1..joint6 (rad), gripper (m)]` 到 `/control/joint_states`。
- **Mac 本地 MuJoCo Pipeline 验证**：复用 Google DeepMind 官方 `mujoco_menagerie/agilex_piper/piper.xml`，在无真机、无 GPU 环境下完整验证项目 A & B 软件管线并录制闭环 MP4 回放视频（仅验证软件 Pipeline，非验证模型真实泛化）。

---

## 目录结构

```text
piper-vla-workspace/
├── configs/
│   └── piper_hardware.yaml               # 15 Hz、真实关节限位、ROS 2 相机话题、D405/C960 键名、双卡端点、空抓阈值
├── train_colab/                          # 【Colab 5x Ultra 遥控训练 & 数据集门禁】
│   ├── colab_launch.sh                   # 对齐 google-colab-cli 0.8.1：colab run --timeout 0 --keep + 日志导出 + 自动 stop
│   ├── colab_train_lerobot_pi05.py       # Colab 内运行：补 q01/q99 统计 + lerobot-train pi05 PEFT LoRA
│   └── inspect_dataset_health.py         # 质检门禁：零依赖元数据体检 + 可选 pyarrow 逐帧 NaN/因果超前/静止率扫描 + JSON 导出
├── server_deploy/                        # 【租用双显卡分卡部署】
│   ├── start_vla_server.sh               # GPU 卡 1：官方 lerobot-policy-server (兼容 v0.4-0.6 & v0.7+ remote, port 8000)
│   ├── start_sam3_server.sh              # GPU 卡 2：RLinf/RPent components/models/sam3/server.py (port 8001)
│   └── ssh_tunnels.sh                    # Linux 控臂机运行：双卡 SSH 本地端口转发
├── client_piper/                         # 【项目 A：15Hz 异步 RTC 客户端 + ROS 2 无冲突双目 + 安全与空抓恢复】
│   ├── ros2_piper_backend.py             # ROS 2 Jazzy 轻量后端 (/feedback/joint_states, /feedback/tcp_pose -> /control/joint_states)
│   ├── ros2_cameras.py                   # 纯 NumPy ROS 2 双目与深度话题订阅器（零 USB 冲突、含断帧 staleness 保护）
│   ├── lerobot_rtc_client.py             # 官方 LeRobot gRPC 客户端 (LeRobotAsyncPolicyClient) + Mac 本机联调 HTTP 客户端
│   ├── piper_backend.py                  # pyAgxArm 直连后端 + Mac Mock 后端 + 有界收敛平滑停放
│   ├── async_chunk_buffer.py             # 异步动作块队列（延迟跳帧、RTC 尾部切片透传、清空作废在途推理、断联看门狗）
│   ├── safety_guard.py                   # 关节硬限位、速度夹紧(<=0.45 rad/s)、防积分饱和跟随上限、余弦归位、夹爪热保护
│   ├── grasp_recovery.py                 # 夹爪宽度空抓/滑落检测与自动退回重抓状态机
│   └── run_inference.py                  # 主入口 (--ros2 / --real / --mock，支持 --policy-path 与 --http-policy)
├── rpent_piper/robots/piper/             # 【项目 B：RLinf/RPent 官方标准插件包】
│   ├── __init__.py                       # 导出 get_robot_spec & get_toolkit
│   ├── robot_spec.py                     # 注册 --robot piper、Prompt 与双卡参数
│   ├── toolkit.py                        # segment(支持实时 base64 PNG 与鲁棒中值深度) / back_project / stage_above / pi0_pick / release
│   ├── ros2_runtime.py                   # ROS 2 Jazzy + agx_arm_ros MoveIt 2 + Card 1/Card 2 完整装配入口
│   ├── handeye_3d.py                     # 兼容真实 D405 calibration JSON 的 Eye-in-Hand 3D 反投影
│   └── memory_manager.py                 # 三层记忆 (global/task-family/task-specific) 与 0-LLM Flash Mode 引擎
├── sim_mujoco/                           # 【Mac 本地 MuJoCo Pipeline 验证套件】
│   ├── piper_mujoco_env.py               # 官方 mujoco_menagerie/agilex_piper 桌面场景、顶部无遮挡 D405 视角与 Jacobian IK
│   ├── local_servers.py                  # 本机双端口模拟服务端 (Card 1 VLA+RTC & Card 2 SAM 3)
│   ├── verify_project_a_pipeline.py      # MuJoCo 项目 A 全链路验证 + 输出 PNG 视图与 15fps 闭环 MP4
│   └── verify_project_b_pipeline.py      # MuJoCo 项目 B 3D 反投影+三层记忆+Flash Mode 验证 + 输出 PNG 与 MP4
├── scripts/
│   └── setup_mac_dev.sh                  # Mac 一键安装 uv + google-colab-cli + MuJoCo + Menagerie PiPER
├── tests/
│   └── test_full_pipelines.py            # 11 项全量自动化单元测试（涵盖安全、RTC、ROS 2 契约、Colab CLI、项目 B 与数据门禁）
└── HANDOFF_REPORT.md                     # 详细工程交付与验证报告
```

---

## Mac 本机使用与验证步骤

```bash
# 1. 确保当前终端加载 ~/.local/bin（uv / colab）
source ~/.zshrc

# 2. 首次登录/核验 Google Colab 5x Ultra 账号（会弹出浏览器 OAuth 授权）
colab sessions

# 3. 跑全量 11 项自动化单元测试
.venv/bin/python -m unittest discover -s tests -v

# 4. 跑 MuJoCo 项目 A & B 闭环验证（输出 PNG 与 15fps MP4 回放至 outputs/）
.venv/bin/python -m sim_mujoco.verify_project_a_pipeline
.venv/bin/python -m sim_mujoco.verify_project_b_pipeline

# 5. 对新采集的干净数据集跑完整 Parquet 逐帧质检门禁（零 Blocker 时退出码为 0）
~/.local/share/uv/tools/google-colab-cli/bin/python \
  train_colab/inspect_dataset_health.py /path/to/clean_dataset --strict --json-out outputs/dataset_audit.json

# 6. 绑定 GitHub 远程仓库推送代码，供 Colab、租用双显卡与 Linux 控臂机同步
git remote add origin <你的GitHub仓库URL>
git push -u origin main
```
