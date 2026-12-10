#!/usr/bin/env bash
set -euo pipefail
JOYCON_SCRIPTS="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${1:-}" != --install ]]; then
    cat "$JOYCON_SCRIPTS/70-piper-joycon.rules"
    printf '\nOnly if doctor reports a connected but unreadable right Joy-Con:\n'
    printf 'bash %q --install\n' "$JOYCON_SCRIPTS/install_hid_rule.sh"
    exit 0
fi
sudo install -m 0644 "$JOYCON_SCRIPTS/70-piper-joycon.rules" /etc/udev/rules.d/70-piper-joycon.rules
sudo udevadm control --reload-rules
sudo udevadm trigger --subsystem-match=hidraw
printf 'Rule installed. Reconnect the Joy-Con in the active desktop session.\n'
