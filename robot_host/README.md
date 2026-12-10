# PiPER 机器人宿主机

这份源码对应 Ubuntu / ROS 2 Jazzy 上的 AgileX PiPER 单臂、右 Joy-Con、腕部 RealSense D405 和固定 EMEET C960。真机的采集、标定、LeRobot v3.0 导出与 ROS 执行接口都在本目录。完整工程说明列出了节点、话题、服务、单位、采样时序、标定算法、驱动版本、清洗门禁与数据交付命令。下载 HTML 后可离线打开，在已配置的宿主机上可运行 `joydoc`。[宿主机工程说明](joycon_ws/docs/PiPER机器人宿主机工程说明.html)

## 从哪份代码开始

| 工作 | 代码入口 |
| --- | --- |
| CAN 诊断、驱动、关节与夹爪控制 | [piper_tools](piper_tools/)、[piper_control](agx_arm_ws/src/piper_control/)、[驱动与相机补丁](patches/) |
| D405 眼在手上标定、棋盘位姿复测、C960 内外参 | [手眼采样入口](piper_handeye.sh)、[标定求解包](handeye_ws/src/handeye_calibration_ros/)、[C960 入口](piper_c960_calibrate.sh)、[相机节点](agx_arm_ws/src/piper_capture/) |
| Joy-Con、DualSense 遥操作，IK、按钮与夹爪 | [Joy-Con 控制器](agx_arm_ws/src/piper_joycon/)、[DualSense 控制器](agx_arm_ws/src/piper_dualsense/)、[终端命令](joycon_ws/bin/joycon)、[现场默认参数](joycon_ws/config/defaults.bash) |
| 原始录制、标注、批量清洗、质检、汇总 | [piper_capture](agx_arm_ws/src/piper_capture/piper_capture/)、[固定版本的 LeRobot 数据工具](agx_arm_ws/vendor/) |
| 计算主机远程策略的真机执行接口 | [LeRobot ROS 2 Robot 插件及运行说明](agx_arm_ws/clients/lerobot_robot_piper_ros/README.md) |
| 前期 MuJoCo 双相机、关节运动与回放实验 | [五个实验脚本](piper_mu/scripts/)、[自定义场景与相机模型](mujoco_menagerie/agilex_piper/) |

## 已配置宿主机的日常采集

以下命令沿用现场的目录布局和已构建的 ROS 工作区。终端脚本中有固定路径 `/home/minghuaz/pan1`。克隆仓库后，`robot_host/` 下的相对路径对应这一级。迁移到其他主机时，需配置相应路径、构建工作区并安装驱动。驱动准备、使能、采集前检查按完整工程说明执行。

在录制终端载入环境并启动遥操作采集。

```bash
source ~/pan1/joycon_ws/setup.bash
joycon record --execute
```

在另一个同样载入环境的终端开始、结束一条示范。普通成功示范直接使用 `joycon episode stop`。需要记录首次抓空、重抓成功时使用下面的标注。英文任务默认是 `put the green block into the brown container`，可用 `--task` 单独指定。

```bash
joycon episode start
joycon episode stop --result success --label regrasp
```

录完一批后按原始集合执行清洗。终端列出未成功的编号。使用自定义原始集合时，给管理命令传入采集时相同的 `--dataset`。可以用 `joycon episode delete 编号` 预览对应示范和裁剪版的删除范围。

```bash
joycon episode list
joycon episode clean
```

多条合格示范通过 `pi05_release` 汇总。将两个会话路径和新的输出路径设为实际值后执行下例。输出的 `lerobot/` 用于同步训练，平级的 `depth/` 保存对齐深度，`report.json` 记录各条质检结果和来源。

```bash
ws="$HOME/pan1/agx_arm_ws"
"$ws/.venv-lerobot-v3/bin/python" -m piper_capture.pi05_release \
  "$SESSION_A" "$SESSION_B" --repo-id local/piper_pi05 --output "$NEW_RELEASE_DIR"
```

## 上游依赖与现场改动

- AgileX ROS 驱动基线为 `286633e0d2edb038ee3a1047d9feb7f614a1c076`。CAN 与控制修改在 `patches/agx_arm_ros.patch`。C960 的时间戳修改在 `patches/usb_cam-timestamp.patch`，基于 usb_cam 0.8.1。两个补丁分别在对应上游源码根目录通过 `git apply --check` 检查后应用。
- 手眼工作区收录现场实际使用的两个 ROS 包及其许可证。求解入口是 `agx_arm_calibration`，位姿变换依赖 `tf_transformations` 1.1.1 与 `transforms3d`（现场版本 0.4.1）。部署时给 ROS Python 环境安装后者。
- LeRobot 数据工具的来源和版本记录在各目录的 `SOURCE_MANIFEST.json`。Joy-Con 参考项目的版本与适配说明放在 [references](references/)。
- 早期仿真实验使用 MuJoCo Menagerie 提交 `98a70c569c4c1b6da467a20012f766ee1f8dc521`。将本目录的两个 XML 放入该版本的 `agilex_piper/`，即可使用上游模型资产。实验脚本沿用现场模型路径。[模型基线](https://github.com/google-deepmind/mujoco_menagerie/tree/98a70c569c4c1b6da467a20012f766ee1f8dc521/agilex_piper)
