#!/bin/bash
# Source AFTER ros2env. Official usb_cam binaries are locally extracted, not system installed.
_piper_ws=/home/minghuaz/pan1/agx_arm_ws
_piper_usb="$_piper_ws/vendor/usb_cam/opt/ros/jazzy"
export AMENT_PREFIX_PATH="$_piper_usb${AMENT_PREFIX_PATH:+:$AMENT_PREFIX_PATH}"
export LD_LIBRARY_PATH="$_piper_usb/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$_piper_ws/src/piper_capture:/home/minghuaz/pan1/openpi/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
export PIPER_DATA_ROOT="${PIPER_DATA_ROOT:-/home/minghuaz/pan1/piper_data}"
export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-$PIPER_DATA_ROOT/lerobot}"
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-$PIPER_DATA_ROOT/openpi_cache}"
export HF_HOME="${HF_HOME:-$PIPER_DATA_ROOT/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
unset _piper_ws _piper_usb
