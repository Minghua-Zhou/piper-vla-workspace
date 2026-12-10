#!/bin/bash
# Safe validation: the real driver is read only. --execute is used only with isolated ROS mocks.
set -eo pipefail
source /opt/ros/jazzy/setup.bash
source /home/minghuaz/pan1/agx_arm_ws/install/setup.bash
cd /home/minghuaz/pan1/piper_tools
mkdir -p logs
/usr/bin/python3 -m unittest discover -s tests -v 2>&1 | tee logs/unit_tests.txt
/usr/bin/python3 tests/run_ros_integration.py 2>&1 | tee logs/ros_integration.txt
/usr/bin/python3 piper_cli.py status --json > logs/live_status.json
/usr/bin/python3 piper_cli.py gripper --mm 20 --json > logs/live_gripper_preview.json
# Current posture may already violate a limit; refusing that jog is a valid result.
JOG_EXIT=0
/usr/bin/python3 piper_cli.py jog --joint joint1 --deg 0.5 --json > logs/live_jog_preview.json 2>logs/live_jog_preview.stderr || JOG_EXIT=$?
if [[ "$JOG_EXIT" != 0 && "$JOG_EXIT" != 2 ]]; then
    cat logs/live_jog_preview.stderr
    exit "$JOG_EXIT"
fi
echo "Real-driver checks only used status and previews; no enable or motion commands were sent."
echo "Real jog preview exit: $JOG_EXIT. Reports: /home/minghuaz/pan1/piper_tools/logs"
