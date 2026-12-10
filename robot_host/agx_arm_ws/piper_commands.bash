# BEGIN PIPER COMMANDS
# Workspace-owned functions; ~/.bashrc only sources this file.
# Source-only command definitions. Loading this block never starts hardware.
_piper_ros() (
    source /opt/ros/jazzy/setup.bash || return
    source /home/minghuaz/pan1/agx_arm_ws/install/setup.bash || return
    source /home/minghuaz/pan1/agx_arm_ws/src/piper_capture/scripts/env.sh || return
    /usr/bin/python3 /opt/ros/jazzy/bin/ros2 "$@"
)

_piper_can() {
    local piper_can_name=can0 piper_can_rate=1000000 piper_can_usb=''
    while (( $# )); do
        case "$1" in
            --interface|--can|-c)
                [[ $# -ge 2 ]] || { echo "$1 requires a value" >&2; return 2; }
                piper_can_name=$2; shift 2 ;;
            --bitrate|-b)
                [[ $# -ge 2 ]] || { echo "$1 requires a value" >&2; return 2; }
                piper_can_rate=$2; shift 2 ;;
            --usb-address|-u)
                [[ $# -ge 2 ]] || { echo "$1 requires a value" >&2; return 2; }
                piper_can_usb=$2; shift 2 ;;
            -h|--help)
                echo 'pipercan [--interface/-c can0] [--bitrate/-b 1000000] [--usb-address/-u USB_ADDRESS]'
                return 0 ;;
            *) echo "Unknown CAN option: $1; use pipercan --help" >&2; return 2 ;;
        esac
    done
    [[ "$piper_can_name" =~ ^[a-zA-Z0-9_.-]+$ && "$piper_can_rate" =~ ^[0-9]+$ ]] || {
        echo 'Invalid CAN interface or bitrate' >&2; return 2;
    }
    bash /home/minghuaz/pan1/agx_arm_ws/src/agx_arm_ros/scripts/can_activate.sh \
        "$piper_can_name" "$piper_can_rate" "$piper_can_usb"
}

piper() {
    local piper_subcommand=${1:-help}
    if (( $# )); then shift; fi
    case "$piper_subcommand" in
        help|-h|--help)
            cat <<'PIPER_HELP'
PiPER commands (loading .bashrc does not enable or move the arm)
  pipercan [--interface can0] [--bitrate 1000000]
  piperstart [--speed 10]              Driver speed 1..100%, default 10%; auto_enable=false
  piper doctor | status | pad         Read-only checks
  piper prepare -x                    Explicitly enable and hold current pose
  piper run -x [-s 1]                  DualSense teleop without recording
  piper record -x --cameras -t TASK    DualSense recording; default NO HOMING
    --home / -H                       Optional six-axis zero pose before recording
    --home-timeout SECONDS            Only with --home; default 90
    --speed / -s 1                    Speed scale 0.25..10, default 1
    --output / -o DIRECTORY           Session root directory
    --episode / -n NAME               Unique session ID
    --format / -f FORMAT              compact (default), mcap, aligned, lerobot-v3, openpi-v21
    --dataset DIRECTORY              Append compact episodes to this bundle
    --dataset-format FORMAT          openpi-v2.1 (default), v3.0
    --fps 15 --max-dt-ms 50           Dataset sampling and observation tolerance
    --crf 20 --video-preset veryfast  H.264 quality and encoder speed
    --global-width 1280 --global-height 720 --global-fps 15
    --wrist-profile 640x480x15        Camera options apply to newly started cameras
  piperepisode start -t TASK          Start one demonstration (also accepts --task)
  piperepisode stop|discard|status    Save, discard uncommitted frames, or inspect
    --image-mode video|image          LeRobot RGB storage
    --duration / -d SECONDS           0 = until Ctrl-C
    --no-preview                     Disable the two camera windows
  piper capture record ...            Standalone passive recorder, native options
  piper inspect|export|validate ...    Existing piper_capture offline commands
  piper lerobot|check|view ...         Dataset export, quality checks, RGB preview
  piper import-bag RAW --dataset DIR  Offline compact import; existing raw data retained
  piper wrist                         Start the existing D405 configuration
  piper overview [--calibration FILE] Start C960, optionally with calibration
  piper handeye [--preview|--check]    Existing hand-eye workflow
  piper calibrate --help              Existing C960 calibration workflow
Short commands: piperprepare, piperrecord, piperteleop, piperstatus,
               piperdoctor, pipercapture, piperexport, pipercheck.
Use COMMAND --help for detailed options. -x/--execute allows real enable/motion.
PIPER_HELP
            ;;
        can) _piper_can "$@" ;;
        driver|start) bash /home/minghuaz/pan1/piper_tools/start_driver.sh "$@" ;;
        doctor|status|pad|prepare|recover|run|simulate|audit)
            bash /home/minghuaz/pan1/piper_dualsense.sh "$piper_subcommand" "$@" ;;
        record)
            bash /home/minghuaz/pan1/piper_dualsense.sh run --record "$@" ;;
        capture)
            _piper_ros run piper_capture piper_capture "$@" ;;
        inspect|export|validate|lerobot|check|compact-record|episode|import-bag|view|openpi-check)
            _piper_ros run piper_capture piper_capture "$piper_subcommand" "$@" ;;
        wrist)
            if [[ ${1:-} == --help || ${1:-} == -h ]]; then
                echo 'piper wrist: start the existing D405 RGB/depth configuration'
            elif (( $# )); then
                echo 'piper wrist takes no options' >&2; return 2
            else
                _piper_ros launch piper_capture wrist_existing.launch.py
            fi ;;
        overview)
            local piper_calibration=''
            while (( $# )); do
                case "$1" in
                    --calibration|-c)
                        [[ $# -ge 2 ]] || { echo "$1 requires a file" >&2; return 2; }
                        piper_calibration=$2; shift 2 ;;
                    --help|-h) echo 'piper overview [--calibration/-c /absolute/path/c960.yaml]'; return 0 ;;
                    *) echo "Unknown overview option: $1" >&2; return 2 ;;
                esac
            done
            if [[ -n "$piper_calibration" ]]; then
                if [[ "$piper_calibration" != file://* ]]; then
                    [[ "$piper_calibration" == /* && -f "$piper_calibration" ]] || {
                        echo 'Calibration must be an existing absolute file path' >&2; return 2;
                    }
                    piper_calibration="file://$piper_calibration"
                fi
                _piper_ros launch piper_capture c960.launch.py "camera_info_url:=$piper_calibration"
            else
                _piper_ros launch piper_capture c960.launch.py
            fi ;;
        handeye) bash /home/minghuaz/pan1/piper_handeye.sh "$@" ;;
        calibrate) bash /home/minghuaz/pan1/piper_c960_calibrate.sh "$@" ;;
        *) echo "Unknown piper command: $piper_subcommand; use piper --help" >&2; return 2 ;;
    esac
}

pipercan()     { piper can "$@"; }
piperstart()   { piper driver "$@"; }
piperprepare() { piper prepare "$@"; }
piperrecord()  { piper record "$@"; }
piperteleop()  { piper run "$@"; }
piperstatus()  { piper status "$@"; }
piperdoctor()  { piper doctor "$@"; }
pipercapture() { piper capture "$@"; }
piperexport()  { piper export "$@"; }
pipercheck()   { piper check "$@"; }
piperepisode(){ piper episode "$@"; }
piperwrist()   { piper wrist "$@"; }
piperoverview(){ piper overview "$@"; }
# END PIPER COMMANDS
