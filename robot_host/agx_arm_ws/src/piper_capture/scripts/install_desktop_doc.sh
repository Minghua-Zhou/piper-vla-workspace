#!/usr/bin/env bash
set -euo pipefail
piper_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)"
exec bash "$piper_root/joycon_ws/scripts/install_desktop_doc.sh" "$@"
