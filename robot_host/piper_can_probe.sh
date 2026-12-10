#!/usr/bin/env bash
set -e

workspace=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec /usr/bin/python3 "$workspace/agx_arm_ws/src/agx_arm_ros/scripts/probe_piper_can.py" "$@"
