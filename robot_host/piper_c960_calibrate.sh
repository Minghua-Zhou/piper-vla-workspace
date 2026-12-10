#!/usr/bin/env bash
set -eo pipefail

mode="${1:-}"
if (( $# != 1 )) ||
    [[ "$mode" != --camera && "$mode" != --view && "$mode" != --intrinsics && "$mode" != --extrinsics ]]; then
    printf '用法 bash %s [--camera | --view | --intrinsics | --extrinsics]\n' "$0" >&2
    exit 2
fi

workspace=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source /opt/ros/jazzy/setup.bash
source "$workspace/agx_arm_ws/install/local_setup.bash"
source "$workspace/agx_arm_ws/src/piper_capture/scripts/env.sh"

ros2=(/usr/bin/python3 /opt/ros/jazzy/bin/ros2)
result_dir="$PIPER_DATA_ROOT/calibration/c960"
square_size="${PIPER_CHESSBOARD_SQUARE_M:-0.010}"

case "$mode" in
    --camera)
        mkdir -p "$result_dir"
        intrinsics=$(/usr/bin/python3 -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve().as_uri())' \
            "$result_dir/c960_intrinsics.yaml")
        exec "${ros2[@]}" launch piper_capture c960.launch.py "camera_info_url:=$intrinsics"
        ;;
    --view)
        if [[ -z "${DISPLAY:-}${WAYLAND_DISPLAY:-}${QT_QPA_PLATFORM:-}" ]] ||
            ! viewer_prefix=$("${ros2[@]}" pkg prefix rqt_image_view 2>/dev/null); then
            printf '打开 C960 预览需要本机图形桌面和 rqt_image_view。\n' >&2
            exit 1
        fi
        printf 'C960 原始画面预览。采外参时运行 bash ~/pan1/piper_c960_calibrate.sh --extrinsics。\n'
        exec /usr/bin/python3 "$viewer_prefix/lib/rqt_image_view/rqt_image_view" /piper/global/image_raw
        ;;
    --intrinsics)
        if ! "${ros2[@]}" pkg prefix camera_calibration >/dev/null 2>&1; then
            printf '请先在本机安装官方内参工具。\nsudo apt install ros-jazzy-camera-calibration\n' >&2
            exit 1
        fi
        exec "${ros2[@]}" run camera_calibration cameracalibrator \
            --camera_name c960 --size 11x8 --square "$square_size" --ros-args \
            -r image:=/piper/global/image_raw -r camera/set_camera_info:=/piper/global/c960/set_camera_info
        ;;
    --extrinsics)
        exec /usr/bin/python3 -B -m piper_capture.c960_extrinsics \
            "$PIPER_DATA_ROOT/calibration/d405_chessboard" "$result_dir" "$square_size"
        ;;
esac
