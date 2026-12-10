#!/bin/bash
# Start/reuse the installed official ROS driver; do not open CAN here.
set -eo pipefail
piper_start_speed=${PIPER_DRIVER_DEFAULT_SPEED:-10}
while (( $# )); do
    case "$1" in
        --speed|--speed-percent|-s)
            [[ $# -ge 2 ]] || { echo "$1 requires a value" >&2; exit 2; }
            piper_start_speed=$2; shift 2 ;;
        --help|-h)
            echo "piperstart [--speed/-s PERCENT]: start/reuse official driver, speed 1..100 (default ${PIPER_DRIVER_DEFAULT_SPEED:-10}), auto_enable=false"
            echo 'Speed applies only to a newly started driver; an existing driver is reused without changes.'
            exit 0 ;;
        *) echo "Unknown driver option: $1; use piperstart --help" >&2; exit 2 ;;
    esac
done
[[ "$piper_start_speed" =~ ^([1-9][0-9]?|100)$ ]] || { echo 'Driver speed must be an integer 1..100' >&2; exit 2; }
source /opt/ros/jazzy/setup.bash
source /home/minghuaz/pan1/agx_arm_ws/install/setup.bash
set -u
cd /home/minghuaz/pan1/agx_arm_ws

CHECK=0
/usr/bin/python3 - <<'PY' || CHECK=$?
import re
import sys
import time
from pathlib import Path
import rclpy
from rclpy.node import Node

rclpy.init(args=[])
node = Node('piper_start_driver_check', enable_rosout=False)
try:
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
    nodes = node.get_node_names_and_namespaces()
    existing = [(name, ns) for name, ns in nodes if name == 'agx_arm_ctrl_single_node']
    pubs = node.get_publishers_info_by_topic('/feedback/joint_states')
    if len(existing) == 1 and existing[0][1] == '/':
        print('Existing official driver found; reuse it. No second CAN driver will be started.')
        sys.exit(0)
    if existing or pubs:
        print('Another/namespaced/duplicate arm node or feedback publisher exists. Refusing to start a second driver.', file=sys.stderr)
        sys.exit(1)
    for path in Path('/proc/net/can').glob('rcvlist_*'):
        if re.search(r'^\s*(?:can0|any)\s+0*[0-9a-f]', path.read_text(), re.M | re.I):
            print('A CAN receiver is already registered, but no official ROS driver was discovered. Stop other CAN/SDK tools and check ROS_DOMAIN_ID before starting.', file=sys.stderr)
            sys.exit(1)
    sys.exit(3)
finally:
    node.destroy_node()
    rclpy.try_shutdown()
PY
if [[ "$CHECK" == 0 ]]; then
    exit 0
elif [[ "$CHECK" != 3 ]]; then
    exit "$CHECK"
fi

# The local SDK checkout is needed on this host; process-local path only.
# Do not install packages or modify .bashrc / the official driver.
if ! /usr/bin/python3 -c 'from pyAgxArm import AgxArmFactory' >/dev/null 2>&1; then
    export PYTHONPATH="/home/minghuaz/pan1/pyAgxArm${PYTHONPATH:+:$PYTHONPATH}"
fi
/usr/bin/python3 -c 'from pyAgxArm import AgxArmFactory'
echo "Starting official driver with auto_enable=false, speed_percent=$piper_start_speed."
exec /usr/bin/python3 /opt/ros/jazzy/bin/ros2 launch agx_arm_ctrl start_single_agx_arm.launch.py \
    can_port:=can0 arm_type:=piper effector_type:=agx_gripper auto_enable:=false "speed_percent:=$piper_start_speed"
