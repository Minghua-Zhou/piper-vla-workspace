#!/usr/bin/env bash
set -eo pipefail

mode="${1:-}"
if (( $# > 1 )) || [[ -n "$mode" && "$mode" != --preview && "$mode" != --view && "$mode" != --check ]]; then
    printf '用法 bash %s [--preview | --view | --check]\n' "$0" >&2
    exit 2
fi
if [[ "$mode" != --view && ! -t 0 ]]; then
    printf '请在可以按回车的终端运行此脚本。\n' >&2
    exit 2
fi

workspace=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source /opt/ros/jazzy/setup.bash

viewer=()
if [[ -n "$mode" ]]; then
    if [[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}${QT_QPA_PLATFORM:-}" ]] &&
        viewer_prefix=$(ros2 pkg prefix rqt_image_view 2>/dev/null); then
        viewer=(/usr/bin/python3 "$viewer_prefix/lib/rqt_image_view/rqt_image_view" /chessboard_pose/image)
    else
        printf '打开预览需要本机图形桌面和 rqt_image_view。\n' >&2
    fi
fi
if [[ "$mode" == --view ]]; then
    if (( ${#viewer[@]} == 0 )); then
        exit 1
    fi
    exec "${viewer[@]}"
fi

source "$workspace/agx_arm_ws/install/local_setup.bash"
if [[ "$mode" != --check ]]; then
    source "$workspace/handeye_ws/install/local_setup.bash"
fi

tcp_topic=/feedback/tcp_pose
board_topic=/chessboard_pose/pose
result_dir="${PIPER_DATA_ROOT:-$workspace/piper_data}/calibration/d405_chessboard"
if [[ "$mode" == --check ]]; then
    shopt -s nullglob
    calibration_results=("$result_dir"/*_calibration.json)
    shopt -u nullglob
    if (( ${#calibration_results[@]} == 0 )); then
        printf '在 %s 找不到已保存的标定结果。\n' "$result_dir" >&2
        exit 1
    fi
    calibration_file=${calibration_results[-1]}
fi
detector_pid=
preview_pid=

cleanup() {
    if [[ -n "$preview_pid" ]]; then
        # RQt closes its Qt window on SIGINT.
        kill -INT "$preview_pid" 2>/dev/null || true
        if ! timeout 3s tail --pid="$preview_pid" -s 0.1 -f /dev/null >/dev/null 2>&1; then
            kill -KILL "$preview_pid" 2>/dev/null || true
        fi
        wait "$preview_pid" 2>/dev/null || true
    fi
    if [[ -n "$detector_pid" ]]; then
        kill -TERM "$detector_pid" 2>/dev/null || true
        wait "$detector_pid" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

wait_for_pose() {
    local position
    position=$(ros2 topic echo "$1" geometry_msgs/msg/PoseStamped --no-daemon \
        --qos-reliability reliable --field pose.position.z --once --timeout "$2") || return 1
    [[ -n "$position" ]]
}

printf '正在检查 Piper 的 TCP 反馈。\n'
if ! wait_for_pose "$tcp_topic" 8; then
    printf '未收到 %s。请确认 Piper 驱动和 CAN 已启动。\n' "$tcp_topic" >&2
    exit 1
fi

publishers=$(ros2 topic info "$board_topic" --no-daemon 2>/dev/null \
    | awk '/^Publisher count:/ { print $3 }' || true)
square_size_m="${PIPER_CHESSBOARD_SQUARE_M:-0.010}"
case "$publishers" in
    ''|0)
        capture_prefix=$(ros2 pkg prefix piper_capture)
        "$capture_prefix/lib/piper_capture/chessboard_pose" --ros-args \
            -p "square_size_m:=$square_size_m" &
        detector_pid=$!
        ;;
    1)
        if [[ -n "${PIPER_CHESSBOARD_SQUARE_M:-}" ]]; then
            printf '请先退出已有的棋盘格检测节点，以便应用新的格长。\n' >&2
            exit 1
        fi
        printf '复用已运行的棋盘格检测节点。\n'
        ;;
    *)
        printf '%s 有多个发布者。请只保留一个棋盘格检测节点。\n' "$board_topic" >&2
        exit 1
        ;;
esac

if (( ${#viewer[@]} > 0 )); then
    "${viewer[@]}" </dev/null &
    preview_pid=$!
fi

printf '让 D405 看清整块棋盘，正在等待棋盘位姿。\n'
if ! wait_for_pose "$board_topic" 30; then
    printf '未收到棋盘位姿。请确认 D405 正在出图，且整块棋盘清晰入镜。\n' >&2
    exit 1
fi

if [[ "$mode" == --check ]]; then
    PYTHONPATH="$workspace/agx_arm_ws/src/piper_capture${PYTHONPATH:+:$PYTHONPATH}" \
        /usr/bin/python3 -B -m piper_capture.handeye_check "$calibration_file" "$tcp_topic" "$board_topic"
    exit
fi

mkdir -p "$result_dir"
minimum_samples=30
printf '两路位姿已就绪。每次停稳后按回车，等两路 [ok] 再移动。采满 %d 组后可输入 q 计算并保存。\n' "$minimum_samples"
printf '保存目录 %s\n' "$result_dir"
ros2 run handeye_calibration_ros agx_arm_calibration --ros-args \
    -p mode:=eye_in_hand -p "min_num:=$minimum_samples" \
    -p "agx_arm_topic:=$tcp_topic" -p "marker_topic:=$board_topic" \
    -p "result_save_path:=$result_dir"
