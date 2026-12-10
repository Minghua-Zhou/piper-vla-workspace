# PiPER 真机基础控制

宿主机流程与点动入口见 [工程说明](../joycon_ws/docs/PiPER机器人宿主机工程说明.html#arm)。

宿主机流程与点动入口见 [工程说明](../joycon_ws/docs/PiPER机器人宿主机工程说明.html#arm)。

入口为 `/home/minghuaz/pan1/piper_tools/piper_cli.py`，固定使用系统 `/usr/bin/python3`（3.12）。只通过 ROS 2 Jazzy 访问已安装的官方 `agx_arm_ctrl`，不导入 SDK、不打开 CAN，也不自动调用使能服务。官方驱动源码、已有 `ros2env` / `pipercan` 定义均保持原样。

本机接口详情见 [INTERFACES.md](INTERFACES.md)。`piper_model.json` 保存了本机 PiPER 配置、URDF 与夹爪回调的限位及源文件哈希；这些文件变更后，工具会要求重新核对接口。

**此前记录的现场条件：** 2026-11-15 曾读取到 `joint2=-1.901°`、`joint3=+2.272°`；对应本机配置范围为 `[0°,180°]`、`[-170°,0°]`。以最新 `status` 为准；包含越限值的六轴目标会被拒绝，包括点动其他轴的目标。首次点动前，请现场确认机械零位与姿态，让六轴反馈均进入有效范围。工具不会自动回零、重设零位或放宽限位。

## 可复制的现场流程

1. **终端 1，工作目录 `~/pan1/agx_arm_ws`：启动或复用驱动。不会自动使能，不下发运动目标。**

   ```bash
   cd ~/pan1/agx_arm_ws
   ros2env
   pipercan
   bash ~/pan1/piper_tools/start_driver.sh
   ```

   保持此终端运行。脚本先检查现有 `/agx_arm_ctrl_single_node`，发现已有节点则复用；若有其他反馈发布者、重复节点或未识别的 CAN 接收者则拒绝再启动。没有驱动时，实际启动参数为：

   ```text
   start_single_agx_arm.launch.py can_port:=can0 arm_type:=piper effector_type:=agx_gripper auto_enable:=false speed_percent:=10
   ```

   非交互 shell 中启动脚本会执行与 `ros2env` 等价的两个 `source`。若本机尚未安装 SDK 的 Python 包，它只在自己的进程中补充本地 SDK 路径；不会修改 `.bashrc` 或安装依赖。

2. **终端 2，工作目录 `~/pan1/piper_tools`：查看实际状态，只读。**

   ```bash
   cd ~/pan1/piper_tools
   ros2env
   /usr/bin/python3 piper_cli.py status
   ```

   输出 `joint1`–`joint6` 的 rad / degree、夹爪 mm、六轴及夹爪使能与故障状态。`[当前反馈超出配置限位]` 必须先在现场核实。需要机器可读输出时使用 `status --json`。

3. **终端 2，同一工作目录：由你按实际姿态选轴和方向，只预览。**

   ```bash
   read -r -p '关节名（joint1 至 joint6）：' JOG_JOINT
   read -r -p '有符号相对角度（0 < 绝对值 <= 2 度）：' JOG_DEG
   /usr/bin/python3 piper_cli.py jog --joint "$JOG_JOINT" --deg="$JOG_DEG"
   /usr/bin/python3 piper_cli.py gripper --mm 20
   ```

   这两条 Python 命令都不发布目标。不符合限位的 jog 会列出越限轴并返回非零。预览时未使能的提示是执行阻止项，不会由工具自动处理。

4. **终端 2，同一工作目录：你在现场决定后手动打开控制门并使能六轴。**

   ```bash
   ros2 service call /control_enable std_srvs/srv/SetBool '{data: true}'
   ros2 service call /enable_agx_arm std_srvs/srv/SetBool '{data: true}'
   /usr/bin/python3 piper_cli.py status
   ```

   **`/enable_agx_arm` 会使能电机，可能产生保持力或姿态变化。** 确认服务返回 `success: true`，且六个关节的 `enabled=true`、诊断无故障。`/control_enable` 只打开接收运动命令的门，不替代电机使能。

5. **终端 2，同一工作目录：单轴点动并读回。下面带 `--execute` 的命令会让机械臂运动。**

   ```bash
   /usr/bin/python3 piper_cli.py jog --joint "$JOG_JOINT" --deg="$JOG_DEG"
   /usr/bin/python3 piper_cli.py jog --joint "$JOG_JOINT" --deg="$JOG_DEG" --execute
   /usr/bin/python3 piper_cli.py status
   ```

   每次调用都基于那次调用的新鲜反馈计算相对目标。完整发送六轴当前位置，只修改指定轴；不包含 `gripper`。一次发送后等待新反馈连续到位至少 0.25 秒，输出实际角度；默认 5 秒到位超时。

6. **终端 2，同一工作目录：现场手动使能夹爪，再控制开度。**

   本机没有独立的夹爪使能 ROS 服务。官方夹爪运动回调会发送包含使能位的命令。为满足“CLI 不自动使能”，`gripper --execute` 要求先读到夹爪已使能。

   先生成一条保持当前开度的 ROS 命令，此步骤只打印，不执行：

   ```bash
   /usr/bin/python3 piper_cli.py status --gripper-enable-command
   ```

   **由你检查并复制执行输出的那条 `ros2 topic pub --once ...` 命令。它会使能夹爪，可能建立夹持力或引起夹爪运动。** 目标为生成命令当时的实际开度，不要在姿态或夹爪状态改变后复用旧命令。之后确认夹爪 `driver_enable_status=true`：

   ```bash
   /usr/bin/python3 piper_cli.py status
   read -r -p '目标夹爪开度（0 至 100 mm）：' GRIPPER_MM
   /usr/bin/python3 piper_cli.py gripper --mm="$GRIPPER_MM"
   /usr/bin/python3 piper_cli.py gripper --mm="$GRIPPER_MM" --execute
   /usr/bin/python3 piper_cli.py status
   ```

   **带 `--execute` 的 gripper 命令会让夹爪运动。** 默认力为 1 N，可显式指定 `--force 1`；允许范围 0.5–3 N。仅发布 `name: [gripper]`，将 mm 除以 1000 后作为米发送，不夹带任何机械臂关节。实际开度误差不超过 0.5 mm 并连续保持后报告到位；夹住物体而未达到目标开度时可能正常触发到位超时，工具不会因此加力或重发。

## 失败时的行为

- 所有动作默认预览，只有 `--execute` 才创建运动发布者；每次最多发布一次，使用 volatile QoS，不保留旧目标。
- 发送前检查本机接口文件、驱动型号和参数、唯一反馈发布者、唯一驱动订阅者、新鲜六轴反馈、六轴使能、机械臂及夹爪故障。夹爪动作还要求夹爪已使能。`speed_percent` 必须为 1–10。
- `jog` 要求待机/CAN 模式；夹爪执行要求 `ctrl_mode=1`（CAN 控制）。仅含 `gripper` 的消息不会切换机械臂模式，结束示教记录和使能也不等于切回 CAN。夹爪同时检查新鲜反馈、使能、故障及活动示教/轨迹状态。
- 关节反馈源时间戳和本机接收年龄均须小于 0.5 秒；诊断须在 1.5 秒内且非 STALE。重复发布同一源时间戳不能刷新有效期。
- 到位判断只使用发送之后的新反馈，不靠固定 sleep 宣称成功。超时、故障或反馈丢失后非零退出，不重发、不等待重连后恢复旧任务。
- CLI 退出不会撤回控制器已经接收的目标，也不等于物理急停。异常时由现场人员确认机械臂状态；后续动作必须重新查看反馈和重新计算目标。
- 本机官方驱动 `_publish_thread` 在反馈恢复且内部 `enable_flag=true` 时有自动重使能逻辑；按要求保留该源码。CLI 自身不会触发或重试使能。需要改变此驱动行为属于另一个改动。
- 本机 `/control_enable` 回调只更新内部变量，没有更新同名 ROS 参数，因而 `status` 展示的 `control_enabled` 是启动值，不能当成实时门控查询。动作流程明确让你现场调用该服务；门关闭时目标可能被驱动忽略并最终超时。

退出码：`0` 成功/合法预览；`2` 参数或目标越限；`3` 反馈中断/等待超时；`4` 接口不匹配/并行动作；`5` 到位超时；`6` 使能或健康条件不满足；`7` 环境或运行错误；`130` 人工中断。

开发验证文件保留在 `tests/`，结果在 `logs/`；它们不是现场操作的必要步骤，无需再运行。真机已经完成状态读取和预览；真机使能与首次动作没有由助手执行。

后续现场结果：用户已手动完成使能，在重启官方驱动、切回 CAN 控制模式后，确认夹爪动作可以执行。机械臂点动仍需按当前反馈满足本机限位，由用户选择轴和方向。

## 夹爪已使能但保持 0 mm

2026-11-15 现场曾出现：`ctrl_mode=2`（示教）、`teach_status=2`（记录已结束）、夹爪已使能且无故障；单次 20 mm 目标发布后实际开度保持 0 mm。因此首先检查当前真实 `ctrl_mode`，不能仅看使能位。

本机 S-V1.9-0 驱动没有独立模式切换 ROS 服务。官方节点初始化的 `speed_percent=10` 会调用 SDK `set_speed_percent`，发送 `ctrl_mode=1`、`move_mode=255` 的模式/速度配置，不发送新的六轴位置目标。可由现场人员在终端 1 Ctrl+C 停止原驱动后，重新运行 `bash ~/pan1/piper_tools/start_driver.sh`，再查看真实反馈是否已为 CAN 模式。该操作可能改变控制器接管状态，请保持现场观察。不要通过发送零关节目标来切换模式。
