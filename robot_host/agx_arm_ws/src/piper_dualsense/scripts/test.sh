#!/usr/bin/env bash
set -eo pipefail
source /opt/ros/jazzy/setup.bash
set -u
PACKAGE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$PACKAGE_DIR:$PACKAGE_DIR/../piper_capture${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1
exec /usr/bin/python3 -m pytest "$PACKAGE_DIR/tests" "$@"
