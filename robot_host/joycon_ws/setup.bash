# Source this file. It configures commands and places the requested desktop
# document; it never starts a driver, enables motors, or starts teleoperation.
if [[ -z "${BASH_VERSION:-}" ]]; then
    printf '请用 Bash 执行：source /home/minghuaz/pan1/joycon_ws/setup.bash\n' >&2
    return 1 2>/dev/null || exit 1
fi
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    printf '请使用 source，而不是 bash：source /home/minghuaz/pan1/joycon_ws/setup.bash\n' >&2
    exit 1
fi

export JOYCON_WS_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
_joycon_ws_had_nounset=0
if [[ "$-" == *u* ]]; then _joycon_ws_had_nounset=1; set +u; fi
if ! source /opt/ros/jazzy/setup.bash; then
    if [[ "$_joycon_ws_had_nounset" == 1 ]]; then set -u; fi
    unset _joycon_ws_had_nounset
    return 1
fi
if ! source /home/minghuaz/pan1/agx_arm_ws/install/setup.bash; then
    if [[ "$_joycon_ws_had_nounset" == 1 ]]; then set -u; fi
    unset _joycon_ws_had_nounset
    return 1
fi
source "$JOYCON_WS_ROOT/config/defaults.bash"
if [[ ":${PATH:-}:" != *":$JOYCON_WS_ROOT/bin:"* ]]; then
    export PATH="$JOYCON_WS_ROOT/bin${PATH:+:$PATH}"
fi
export PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export PYTHONPATH="/home/minghuaz/pan1/agx_arm_ws/src/piper_joycon:/home/minghuaz/pan1/agx_arm_ws/src/piper_dualsense:/home/minghuaz/pan1/agx_arm_ws/src/piper_capture${PYTHONPATH:+:$PYTHONPATH}"
export ROS_LOG_DIR=/home/minghuaz/pan1/piper_joycon_logs/ros

# This runs in the user's ordinary terminal when they source the workspace.
# The agent's restricted session does not execute it or write outside pan1.
if ! bash "$JOYCON_WS_ROOT/scripts/install_desktop_doc.sh" --quiet; then
    printf '桌面文档入口暂未创建；可用 joycon doc 打开，或 joycon desktop 重试。\n' >&2
fi
if [[ "$_joycon_ws_had_nounset" == 1 ]]; then set -u; fi
unset _joycon_ws_had_nounset
