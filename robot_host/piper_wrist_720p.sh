#!/usr/bin/env bash
set -eo pipefail

workspace=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source /opt/ros/jazzy/setup.bash
source "$workspace/agx_arm_ws/install/local_setup.bash"

exec /usr/bin/python3 /opt/ros/jazzy/bin/ros2 launch piper_capture wrist_existing.launch.py \
    depth_module.color_profile:=1280x720x30 "$@"
