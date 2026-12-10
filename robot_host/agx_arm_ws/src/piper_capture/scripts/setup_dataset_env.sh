#!/usr/bin/env bash
# Offline setup using the unmodified upstream dataset source subset and existing
# CPU data dependencies. Does not alter ROS or the OpenPI environment.
set -euo pipefail
piper_ws="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
piper_revision=33cad37054c2b594ceba57463e8f11ee374fa93c
piper_source="$piper_ws/vendor/lerobot-v3-$piper_revision/src"
piper_deps="$piper_ws/.venv-openpi/lib/python3.12/site-packages"
piper_env="$piper_ws/.venv-lerobot-v3"
test -f "$piper_source/lerobot/datasets/lerobot_dataset.py"
test -d "$piper_deps/torch"
/usr/bin/python3 -m venv --without-pip --system-site-packages "$piper_env"
/usr/bin/python3 - "$piper_env" "$piper_source" "$piper_deps" <<'PY'
from pathlib import Path
import sys
env, source, deps = map(Path, sys.argv[1:])
site = env / 'lib/python3.12/site-packages'
(site / '00_lerobot_v3.pth').write_text(str(source) + '\n')
(site / '01_dataset_deps.pth').write_text(str(deps) + '\n')
PY
"$piper_env/bin/python" - <<'PY'
from lerobot.datasets.lerobot_dataset import CODEBASE_VERSION, LeRobotDataset
import datasets, av, torch
assert CODEBASE_VERSION == 'v3.0'
print('Ready:', CODEBASE_VERSION, 'datasets', datasets.__version__, 'PyAV', av.__version__, 'torch', torch.__version__)
PY
