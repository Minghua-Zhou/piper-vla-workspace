# PiPER VLA Workspace（LeRobot 原生 PyTorch π₀.₅ + RPent / Harness VLA）

严格锁定的单臂松灵 PiPER 全栈 PyTorch 工程仓库，已 100% 对齐你真实采集的 **LeRobot v3.0 (15 Hz)** 数据契约与 **Ubuntu + ROS 2 Jazzy** 宿主机接口：

- **底座模型与训练**：`lerobot/pi05_base` + 官方 `huggingface/lerobot` 原生 `pi05` + **PEFT LoRA** + `bfloat16` + `q01/q99` 分位数归一化（Google Colab 5x Ultra A100 遥控训练）。
- **租用双卡分卡部署**：
  - **GPU 卡 1 (`port 8000`)**：官方 `lerobot-policy-server` 运行微调后的 PyTorch `pi05` + 官方 **RTC（Real-Time Chunking）**。
  - **GPU 卡 2 (`port 8001`，项目 B)**：`RLinf/RPent` `SAM 3` 开放词汇分割与 3D 定位服务。
- **Linux 控臂机（Ubuntu + ROS 2 Jazzy）**：读取 15 Hz `/feedback/joint_states` + `observation.images.global` (C960) + `observation.images.wrist` (D405)，经安全限速（`<= 0.45 rad/s`）、平滑归位与空抓恢复护栏后发布绝对 `[joint1..joint6 (rad), gripper (m)]` 到 `/control/joint_states`。
- **Mac 本地 MuJoCo Pipeline 验证**：复用 Google DeepMind 官方 `mujoco_menagerie/agilex_piper/piper.xml`，用于在无真机、无 GPU 环境下验证项目 A & B 整条软件 Pipeline 的正确性（非验证模型真实泛化）。

---

## 目录结构

```text
piper-vla-workspace/
├── configs/
│   └── piper_hardware.yaml               # 15 Hz、真实关节限位、D405/C960 键名、分卡端点、空抓阈值
├── train_colab/                          # 【Colab 5x Ultra 遥控训练】
│   ├── colab_launch.sh                   # Mac 一键拉起 Colab A100 训练、下载权重并自动销毁省 CU
│   ├── colab_train_lerobot_pi05.py       # Colab 内运行：补 q01/q99 统计 + lerobot-train pi05 PEFT LoRA
│   └── inspect_dataset_health.py         # 零依赖本地数据体检（已实测你本机 piper_vla_v2_test）
├── server_deploy/                        # 【租用双显卡分卡部署】
│   ├── start_vla_server.sh               # GPU 卡 1：官方 lerobot-policy-server (pi05 + RTC, port 8000)
│   ├── start_sam3_server.sh              # GPU 卡 2：RPent SAM 3 服务 (port 8001)
│   └── ssh_tunnels.sh                    # Linux 控臂机运行：双卡 SSH 本地端口转发
├── client_piper/                         # 【项目 A：15Hz 异步 RTC 客户端 + 安全与空抓恢复】
│   ├── ros2_piper_backend.py             # ROS 2 Jazzy 轻量后端 (/feedback -> /control/joint_states)
│   ├── piper_backend.py                  # pyAgxArm 直连后端 + Mac Mock 仿真后端
│   ├── lerobot_rtc_client.py             # 官方 LeRobot RTC 适配 + 本机防代理劫持 HTTP 客户端
│   ├── async_chunk_buffer.py             # 异步动作块队列（延迟跳帧、RTC 尾部切片透传、断联看门狗）
│   ├── safety_guard.py                   # 关节硬限位、速度夹紧(<=0.45 rad/s)、余弦归位、夹爪热保护
│   ├── grasp_recovery.py                 # 夹爪宽度空抓/滑落检测与自动退回重抓状态机
│   └── run_inference.py                  # 主入口 (--ros2 / --real / --mock)
├── rpent_piper/robots/piper/             # 【项目 B：RLinf/RPent 官方标准插件包】
│   ├── __init__.py                       # 导出 get_robot_spec & get_toolkit
│   ├── robot_spec.py                     # 注册 --robot piper、Prompt 与双卡参数
│   ├── toolkit.py                        # segment / back_project / stage_above / pi0_pick / release
│   ├── handeye_3d.py                     # 兼容真实 D405 calibration JSON 的 Eye-in-Hand 3D 反投影
│   └── memory_manager.py                 # 三层记忆 (global/task-family/task-specific) 与 Flash Mode 引擎
├── sim_mujoco/                           # 【Mac 本地 MuJoCo Pipeline 验证套件】
│   ├── piper_mujoco_env.py               # 基于官方 mujoco_menagerie/agilex_piper 的桌面场景与双相机
│   ├── local_servers.py                  # 本机双端口模拟服务端 (Card 1 VLA+RTC & Card 2 SAM 3)
│   ├── verify_project_a_pipeline.py      # MuJoCo 项目 A 全链路验证脚本
│   └── verify_project_b_pipeline.py      # MuJoCo / 双卡项目 B 标定+三层记忆+Flash Mode 验证脚本
├── scripts/
│   └── setup_mac_dev.sh                  # Mac 一键安装 uv + google-colab-cli + MuJoCo + Menagerie PiPER
└── tests/
    └── test_full_pipelines.py            # 全量自动化 Pipeline 单元测试（Mac 零依赖即可运行）
```

---

## Mac 本机使用步骤

1. **立刻运行全量零依赖 Pipeline 自动化验证**：
   ```bash
   python3 -m unittest discover -s tests -v
   python3 train_colab/inspect_dataset_health.py ~/piper_testdata/piper_vla_v2_test
   ```
2. **网络/代理恢复后，一键补齐 Mac 的 `uv` + `google-colab-cli` + `MuJoCo` + 官方 Menagerie PiPER 模型**：
   ```bash
   bash scripts/setup_mac_dev.sh
   colab auth login
   .venv/bin/python -m sim_mujoco.verify_project_a_pipeline
   .venv/bin/python -m sim_mujoco.verify_project_b_pipeline
   ```
3. **推送至你的 GitHub 仓库供 Linux 宿主机与租用显卡拉取**：
   ```bash
   git remote add origin <你的GitHub仓库URL>
   git push -u origin main
   ```
