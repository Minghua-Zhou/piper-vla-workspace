# Joy-Con 操作工作空间默认参数。修改后重新 source setup.bash 即生效。
# 命令行参数优先，例如 joycon run --execute --speed 3。
# 本文件只定义参数，不使能、不启动程序。

export JOYCON_SPEED=2                         # 运动速率倍率：0.25..10
export JOYCON_ORIENTATION_GAIN=1              # 默认 1:1，不放大角度；与运动速率不同
export JOYCON_JOINT_MARGIN_DEG=1              # 六轴硬限位内留量：0.1..5 度
export JOYCON_TRANSLATION_FRAME=hand          # hand 在 ZR 时配对，随相对转动；base 为固定基座轴
export JOYCON_HAND_REFERENCE=arm              # ZR 初始前向：arm 机械臂向外；tool 夹爪指向
export JOYCON_TRANSLATION_ATTITUDE=free       # free 纯平移姿态自由；hold 保持朝向并允许腕部补偿
export JOYCON_GRIPPER_OPEN=0.07               # A 键张开宽度：0.005..0.1 米
export JOYCON_SECONDS=0                      # 运行时长：0 为持续运行，正数为秒
export JOYCON_INPUT_TIMEOUT=30               # 连续无新报告的故障超时：0.5..60 秒；150ms 后先保持
export JOYCON_DEVICE=''                      # 空=自动识别右 Joy-Con；或 /dev/hidrawN
export JOYCON_TCP_X=0                        # 工具模型偏移，单位米
export JOYCON_TCP_Y=0
export JOYCON_TCP_Z=0.1425                    # 偏移向量长度不超过 0.3 米
export JOYCON_LOG_DIR=/home/minghuaz/pan1/piper_joycon_logs
export JOYCON_HOME_SPEED_DEG_S=3              # 独立回零关节速度上限：0.25..15 度/秒
export JOYCON_HOME_TIMEOUT=90                 # 回零运动阶段超时：5..600 秒

export JOYCON_SAVE_DIR=/home/minghuaz/pan1/piper_data/joycon # 运行日志/旧 Bag 会话根目录
export JOYCON_RECORD_FORMAT=compact           # compact / mcap / aligned / lerobot-v3 / openpi-v21
export JOYCON_DATASET=/home/minghuaz/pan1/piper_data/datasets/piper_pi05_capture # compact 最终数据集集合
export JOYCON_REPO_ID=local/piper_pi05_capture
export JOYCON_DATASET_FORMAT=v3.0       # pi05 采集固定使用 v3.0
export JOYCON_DATA_FPS=15                     # pi05 输出固定 15 Hz，与控制频率分开
export JOYCON_RGB_CRF=20                      # H.264 CRF，0..35
export JOYCON_VIDEO_PRESET=veryfast           # 编码预设；可用 --video-preset 覆盖
export JOYCON_IMAGE_MODE=''                   # 仅旧导出：空=随格式选择；或 image / video
export JOYCON_TASK='put the green block into the brown container'                        # 用英文描述任务，启动时可用 --task 覆盖
export JOYCON_EPISODE_ID=''                   # 空=自动新建唯一会话；非空不能覆盖已有目录
export JOYCON_START_CAMERAS=1                 # 1=启动缺少的相机，已有相机复用；0=不自动启动
export JOYCON_CAMERA_PREVIEW=1                # 1=双 RGB 桌面预览；0=无窗口
