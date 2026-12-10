# PiPER ROS 2 Robot Client

两端部署目标为官方 LeRobot v0.7.0。旧版 `lerobot.async_inference.robot_client` 使用普通 Queue，其请求缺少 RTC 续接上下文。v0.7.0 的官方 remote 后端负责异步传输、队列快照、动作时序和 RTC 续接，计算机端运行 Policy Server。PiPER 插件只实现 LeRobot 的 Robot 接口。[官方远程推理说明](https://huggingface.co/docs/lerobot/v0.7.0/en/remote_inference)

## 字段与执行

- `/feedback/joint_states` 按名称重排为 joint1 至 joint6 的弧度和 gripper 的米。部署字段后缀 `.pos` 用于官方位置保持接口。训练表中的七个分量沿用相同的顺序和单位。
- 全景读取 `/piper/global/image_raw`，腕部读取 `/piper/wrist/color/image_raw`。两路均转为 640×480 的 RGB8，腕部调用采集器同一提亮函数。策略输入仅选 state 和这两个图像键。
- 客户端按 15 Hz 交给官方引擎调度，官方运行时从远端描述读取 schema，匹配机器人特征，按 `rtc_guided` 交换观测与剩余轨迹。服务端的原生 pi05 使用由 `lerobot/pi05_base` 通过官方 PEFT LoRA 微调后导出的可加载 checkpoint 及其 processors。
- 物理目标依照本机 `piper_model.json` 限位。每步同时相对反馈与上一下发值夹紧，最大间隔按 1/15 s 计算，沿用已有遥操默认上限 3°/s 和 0.005 m/s。官方位置保持使用实际夹紧后的返回值。
- 采集与执行共用控制锁。状态和图像源时间差最多 50 ms，最大年龄 150 ms。命令中断超过 0.3 s 时独立 ROS 看门狗请求 `/emergency_stop` 和关闭 `/control_enable`。现场软件急停入口为 `ros2 service call /piper/rtc/stop std_srvs/srv/Empty '{}'`。故障锁存，恢复时重新启动客户端。

## 计算机端

将同目录的 `server.example.yaml` 中模型路径改为实际导出目录，`listen_endpoints` 改为计算主机实验网 IP。示例执行视野为 10 步，联调时依据实测往返时延设置。由计算主机运行官方 `lerobot-policy-server --config_path=server.yaml`。

## 机器人端

在独立的 Python 3.12 环境中使用 LeRobot 0.7.0 的 remote 与 core_scripts 依赖，保留对 Jazzy 系统 Python 包的访问。载入既有 ROS 工作空间后，仅安装本目录的硬件插件。先用现有流程准备好驱动、已使能且静止的机械臂和双相机。遥操退出后，使用计算机端的实际 IP 连接。

```bash
source /opt/ros/jazzy/setup.bash
source ~/pan1/agx_arm_ws/install/setup.bash
python -m pip install -e ~/pan1/agx_arm_ws/clients/lerobot_robot_piper_ros
lerobot-rollout --inference.type=remote --inference.mode=rtc_guided \
  --inference.endpoint="tcp/${PIPER_SERVER_IP}:7447" --inference.deployment=piper \
  --inference.semantics=piper-absolute-rad-m-v1 --robot.type=piper_ros \
  --fps=15 --task='put the green block into the brown container' --interactive=true
```

交互终端输入 `/start` 后开始执行。ROS 软件急停依赖驱动及 CAN 可用，物理急停保持现场可操作。
