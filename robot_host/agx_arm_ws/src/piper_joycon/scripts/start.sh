#!/usr/bin/env bash
# Environment only. Python owns orchestration and timestamp-based capture.
set -eo pipefail
JOYCON_PACKAGE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source /opt/ros/jazzy/setup.bash
source /home/minghuaz/pan1/agx_arm_ws/install/setup.bash
set -u
export PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export PYTHONPATH="$JOYCON_PACKAGE:/home/minghuaz/pan1/agx_arm_ws/src/piper_dualsense:/home/minghuaz/pan1/agx_arm_ws/src/piper_capture${PYTHONPATH:+:$PYTHONPATH}"
export ROS_LOG_DIR=/home/minghuaz/pan1/piper_joycon_logs/ros
exec /usr/bin/python3 -m piper_joycon "$@"
