#!/usr/bin/env bash
# Load environment only. Pre-record homing requires explicit --home.
set -eo pipefail
PACKAGE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source /opt/ros/jazzy/setup.bash
source /home/minghuaz/pan1/agx_arm_ws/install/setup.bash
set -u
export PYTHONPATH="$PACKAGE_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1
export ROS_LOG_DIR=/home/minghuaz/pan1/piper_dualsense_logs/ros

if [[ "${1:-}" != run ]]; then
    exec /usr/bin/python3 -m piper_dualsense "$@"
fi
LIVE=0
for arg in "$@"; do
    if [[ "$arg" == --execute || "$arg" == -x ]]; then LIVE=1; fi
done
if [[ "$LIVE" == 0 ]]; then
    exec /usr/bin/python3 -m piper_dualsense "$@"
fi
exec /usr/bin/python3 -m piper_dualsense.launcher "$@"
