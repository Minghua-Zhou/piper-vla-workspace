# Mac 端 PiPER VLA 工程交付与验证详细报告

> **工作区路径**：`/Users/goldfish/.gemini/antigravity/scratch/piper-vla-workspace`  
> **锁定技术栈**：`lerobot/pi05_base` + 官方 `huggingface/lerobot` 原生 PyTorch `pi05` + PEFT LoRA + 官方 RTC（Real-Time Chunking）+ `RLinf/RPent`（分卡部署：Card 1 VLA `8000` / Card 2 SAM 3 `8001`）+ Ubuntu ROS 2 Jazzy + AgileX PiPER 单臂（15 Hz LeRobot v3.0 契约）

---

## 一、本轮自动化工程总览：完成了什么

1. **配置与数据契约层（`configs/piper_hardware.yaml`、`client_piper/config.py`）**
   - 锁定 15 Hz 控制与采数频率、真实关节限位、安全停放/就绪位姿、双路图像键名（`observation.images.global` / `observation.images.wrist`）及 ROS 2 相机话题（`/global_cam/image_raw`、`/wrist_cam/color/image_raw`、`/wrist_cam/aligned_depth_to_color/image_raw`）。
   - 修复 `config.py` 中 `hasattr(Cls, k)` 丢弃 `field(default_factory=...)` 列表字段的隐蔽缺陷，改用 `k in Cls.__dataclass_fields__` 并增加单元测试回归断言。

2. **Google Colab 5x Ultra 遥控训练管线（`train_colab/colab_launch.sh`、`train_colab/colab_train_lerobot_pi05.py`）**
   - 核验本机已安装的 `google-colab-cli 0.8.1` 源码后，将遥控脚本完全对齐真实 CLI 语法：
     - 首次 OAuth 登录校验使用 `colab sessions`（而非不存在的 `colab auth login`）；
     - 训练执行使用 `colab run --gpu A100 --high-mem --timeout 0 --keep -s <session> train_colab/colab_train_lerobot_pi05.py ...`（显式关闭 30s 默认静默超时，防止下载 6 GB 权重时被误杀）；
     - 自动下载归档 `colab download -s <session>`、导出运行日志 Notebook `colab log -s <session> -o *.ipynb`，并通过 `EXIT/INT/TERM` trap 强制执行 `colab stop -s <session>` 避免空转扣 CU。

3. **LeRobot v3.0 全项数据集质检门禁（`train_colab/inspect_dataset_health.py`）**
   - 零依赖核心检查：格式版本 `v3.0`、15 Hz、`state[7]`/`action[7]`、双路图像键名、`q01`/`q99` 分位数、绝对值语义推断、夹爪有效行程、双相机均值/对比度及 D405 内参。
   - 深度 Parquet 逐帧检查（检测到 `pyarrow` 时自动启用）：0 NaN/Inf、因果超前误差 `MAE(action[t], state[t+1]) < state[t] < state[t-1]`、首尾静止时长与总静止占比。
   - 支持 `--strict`（有 Blocker 即返回非零退出码）与 `--json-out` 导出结构化报告。

4. **租用双显卡分卡部署与隧道脚本（`server_deploy/`）**
   - `start_vla_server.sh`（Card 1, port `8000`）：兼容 LeRobot v0.7+ (`lerobot-policy-server` / `lerobot.remote.policy_server`) 与 v0.4–0.6 (`lerobot.async_inference.policy_server`)。
   - `start_sam3_server.sh`（Card 2, port `8001`）：按 `RLinf/RPent` 官方真实目录结构优先探测并启动 `components/models/sam3/server.py`。
   - `ssh_tunnels.sh`：Linux 控臂机一键拉起双卡本地端口转发（`127.0.0.1:8000` & `127.0.0.1:8001`）。

5. **项目 A：ROS 2 轻量异步 RTC 客户端与安全护栏（`client_piper/`）**
   - `LeRobotAsyncPolicyClient`（`lerobot_rtc_client.py`）：对接官方 `lerobot-policy-server` gRPC (`AsyncInferenceStub` + `RemotePolicyConfig` + `TimedObservation`)，并保留 `HTTPPolicyClient` 用于 Mac 本地 MuJoCo 闭环联调。
   - `ROS2DualCameraRig`（`ros2_cameras.py`）：纯 NumPy 解码 ROS 2 `sensor_msgs/Image`（支持 `rgb8`/`bgr8`/`rgba8`/`16UC1`/`32FC1`），不依赖 `cv_bridge`，彻底避免与 `c960.launch.py` / `wrist_existing.launch.py` 争夺 USB 句柄，内置断帧 staleness 超时保护。
   - `SafetyGuard` + `PiperBackend` + `AsyncPiperController`：主线程同步采图+读状态（解决 macOS OpenGL 线程亲和崩溃与观测时间错位）、后台线程专职异步推理、基于参考点的速率限幅 + 防积分饱和跟随误差硬护栏（`|q_cmd - q_actual| <= 0.15 rad`，兼顾低刚度关节收敛与碰撞防回弹）、空抓/滑落自动清队列抬升重试、以及异常/信号触发的余弦插值平滑停放。

6. **项目 B：RPent / Harness VLA 标准插件与 ROS 2 运行时（`rpent_piper/robots/piper/`）**
   - 完整实现 `get_robot_spec`、`get_toolkit`、Eye-in-Hand 3D 反投影（兼容真实 D405 calibration JSON）、三层记忆（`global`/`task-family`/`task-specific` JSONL）与 0-LLM Flash Mode。
   - 升级 `toolkit.py` 的 `segment()` 自动将实时腕部 RGB 编码为 base64 PNG 上传至 Card 2 SAM 3，并对 D405 深度图做鲁棒中值采样。
   - 新增 `ros2_runtime.py`，提供在 Ubuntu ROS 2 Jazzy 宿主机上把 `PiperRPentToolkit` 绑定到 `ROS2PiperBackend` + `ROS2DualCameraRig` + Card 1/Card 2 的标准入口。

7. **Mac 本地 MuJoCo Pipeline 闭环验证与视频录制（`sim_mujoco/`）**
   - 基于官方 `mujoco_menagerie/agilex_piper/piper.xml` 装配桌面场景与顶部支架无遮挡 D405 视角，完成项目 A 与项目 B 全链路验证，并输出关键帧 PNG 与 15 fps 闭环回放 MP4 至 `outputs/`。

---

## 二、验证指标实测记录

- **Shell 静态检查**：5/5 个脚本 `bash -n` 全部通过。
- **单元测试**：`.venv/bin/python -m unittest discover -s tests -v` -> **11 / 11 OK**（28.65s）。
- **MuJoCo 项目 A 闭环**：`ticks=61 | chunks=4 | avg_lat=91.0ms | recoveries=3 | peak_qvel=0.539 rad/s | park_err=0.0237 rad | parked=True | video_frames=198`（输出 `outputs/mujoco_project_a_views.png`、`outputs/mujoco_project_a_rollout.mp4`）。
- **MuJoCo 项目 B 闭环**：`3D_backproj_err=0.0000mm | flash_steps=9 | llm_calls=0 | rebound_cube=[0.216, 0.14, 0.014] | peak_qvel=0.415 rad/s | park_err=0.0233 rad | parked=True | video_frames=142`（输出 `outputs/mujoco_project_b_views.png`、`outputs/mujoco_project_b_rollout.mp4`）。
- **真实旧数据深度 Parquet 扫描**：对 `/Users/goldfish/piper_testdata/piper_vla_v2_test` 验证 3168 帧 `0 NaN/Inf`、因果超前 `0.00056 < 0.00095 < 0.00203`，并准确报出腕部欠曝 (`[0.057, 0.079, 0.075]`)、静止率 `56.1%` 与缺少 `q01`/`q99` Blocker（报告已写入 `outputs/legacy_dataset_audit.json`）。

---

## 三、待人工触发的外部账号步骤

1. 在终端刷新 PATH 并完成一次 Colab OAuth 浏览器登录：`source ~/.zshrc && colab sessions`
2. 绑定并推送 GitHub 远程仓库：`git remote add origin <URL> && git push -u origin main`
3. 新数据集采集清洗完成后，跑一次 `inspect_dataset_health.py <clean_dir> --strict`，无 Blocker 即可推送 HF 并在 Mac 端一键运行 `bash train_colab/colab_launch.sh`。
