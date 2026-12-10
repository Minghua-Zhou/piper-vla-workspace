#!/usr/bin/env bash
set -eo pipefail

workspace=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source /opt/ros/jazzy/setup.bash

exec /usr/bin/python3 - "${PIPER_DATA_ROOT:-$workspace/piper_data}/wrist_snapshots" <<'PY'
from datetime import datetime
from pathlib import Path
import sys

import cv2
from cv_bridge import CvBridge
import rclpy
from rclpy.qos import qos_profile_sensor_data
from rclpy.wait_for_message import wait_for_message
from sensor_msgs.msg import Image

topic = '/piper/wrist/color/image_raw'
rclpy.init(args=[])
node = rclpy.create_node('piper_wrist_photo', enable_rosout=False)
try:
    received, frame = wait_for_message(
        Image, node, topic, qos_profile=qos_profile_sensor_data, time_to_wait=8.0,
    )
finally:
    node.destroy_node()
    rclpy.try_shutdown()

if not received:
    raise SystemExit(f'8 秒内未收到 {topic}，请确认 D405 的彩色流正在运行。')

pixels = CvBridge().imgmsg_to_cv2(frame, desired_encoding='bgr8')
directory = Path(sys.argv[1]).expanduser().resolve()
directory.mkdir(parents=True, exist_ok=True)
path = directory / datetime.now().strftime('wrist_%Y%m%d_%H%M%S_%f.png')
temporary = path.with_suffix('.tmp.png')
try:
    if not cv2.imwrite(str(temporary), pixels):
        raise SystemExit(f'保存图像失败，请检查目录权限和磁盘空间。{directory}')
    temporary.replace(path)
finally:
    temporary.unlink(missing_ok=True)

print(f'已保存 {frame.width}×{frame.height} 的腕部彩色图像')
print(path)
PY
