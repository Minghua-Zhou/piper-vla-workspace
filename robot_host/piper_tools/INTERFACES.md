# 本机接口核对

核对日期：2026-11-15。源码和安装目录中的 `agx_arm_ctrl_single_node.py`、`effector/agx_gripper.py` 内容一致。以运行中的安装版本为准，完整 ROS 图和参数保存在 `logs/live_status.json`。

| 接口 | 本机类型 | 字段/行为 |
| --- | --- | --- |
| `/feedback/joint_states` | `sensor_msgs/msg/JointState` | `joint1`–`joint6` 的 position 为 rad；`gripper` 的 position 为 m；按名称解析，不依赖数组顺序 |
| `/feedback/arm_status` | `diagnostic_msgs/msg/DiagnosticArray` | 名称 `arm`；`ctrl_mode, arm_status, mode_feedback, teach_status, motion_status, trajectory_num, err_status, joint_angle_limit, communication_status_joint` |
| `/feedback/motor_status` | `diagnostic_msgs/msg/DiagnosticArray` | 名称 `joint1`–`joint6`；`enabled` 和七类故障标志；驱动 2 Hz 发布，低速反馈过期时 level=STALE |
| `/feedback/gripper_status` | `diagnostic_msgs/msg/DiagnosticArray` | 名称 `gripper`；`driver_enable_status` 和六类故障标志 |
| `/enable_agx_arm` | `std_srvs/srv/SetBool` | `data=true/false` 手动使能/失能六轴；CLI 不调用 |
| `/control_enable` | `std_srvs/srv/SetBool` | 接收外部运动命令的门控；不是使能服务；没有独立查询接口 |
| `/control/move_j` | `sensor_msgs/msg/JointState` | 按名称提取六轴，缺失轴补零，因此 CLI 始终发送六个名称和六个 rad 目标 |
| `/control/joint_states` | `sensor_msgs/msg/JointState` | 仅 `name=['gripper']` 时不会进入机械臂关节控制；position 为 m、effort 为 N |

其他本机运动话题包括 `/control/move_p`、`move_l`（PoseStamped）、`move_c`（PoseArray）、`move_js`、`move_cpv`（JointState）和 `move_mit`（agx_arm_msgs/msg/MoveMITMsg）。基础 CLI 不调用它们，不调用回零或退出示教服务。

本机 Jazzy 的 `DiagnosticStatus.level` Python 类型是 `bytes`，常量 OK 为 `b'\x00'`。CLI 接收时转换为整数 0–3；其余布尔和数值状态来自 KeyValue 字符串，无法解析时按未知处理，执行检查不放行。

标准 PiPER 的限位来自本机 SDK `pyAgxArm/api/constants.py` 的 `ROBOT_JOINT_LIMIT_PRESET_RAD['piper']`，并取与本机 PiPER URDF 的保守交集；保留原始弧度精度，不用其他 Piper 型号的限位。

| 轴 | 名义角度范围 |
| --- | --- |
| joint1 | −150° .. +150° |
| joint2 | 0° .. 180° |
| joint3 | −170° .. 0° |
| joint4 | −100° .. +100° |
| joint5 | −70° .. +70° |
| joint6 | −170° .. +170° |

夹爪回调调用安装版本 `AgxGripperWrapper.move()`，允许宽度 `[0,0.1] m`、力 `[0.5,3] N`。底层 `move_gripper_m` 将 width 转成微米、force 转成毫牛，并设置 `status_code=1`。CLI 不直接调用这些 SDK 方法；这也是它要求夹爪预先手动使能的原因。

夹爪独立控制沿 `_joint_states_callback → _control_gripper_joint` 执行；消息只有 `gripper` 时 `_control_arm_joints` 不发送任何机械臂位置/模式帧。因此夹爪命令本身不会把控制器从示教切回 CAN。CLI 的夹爪执行要求真实反馈 `ctrl_mode=1`；故障、使能、新鲜反馈和活动示教/轨迹检查也保留。此前取消夹爪模式检查并不足以解决控制器模式问题，现已修正。

安装版本源文件：

- `/home/minghuaz/pan1/agx_arm_ws/install/agx_arm_ctrl/share/agx_arm_ctrl/launch/start_single_agx_arm.launch.py`
- `/home/minghuaz/pan1/agx_arm_ws/install/agx_arm_ctrl/lib/python3.12/site-packages/agx_arm_ctrl/agx_arm_ctrl_single_node.py`
- `/home/minghuaz/pan1/agx_arm_ws/install/agx_arm_ctrl/lib/python3.12/site-packages/agx_arm_ctrl/effector/agx_gripper.py`
- `/home/minghuaz/pan1/pyAgxArm/pyAgxArm/api/constants.py`
- `/home/minghuaz/pan1/agx_arm_ws/src/agx_arm_ros/src/agx_arm_description/agx_arm_urdf/piper/urdf/piper_description.urdf`

现场驱动参数已实际读回：`can_port=can0`、`arm_type=piper`、`effector_type=agx_gripper`、`auto_enable=false`、`speed_percent=10`、`fast_mode=false`、`use_sim_time=false`。反馈发布者及两个控制话题订阅者均唯一，为 `/agx_arm_ctrl_single_node`。
