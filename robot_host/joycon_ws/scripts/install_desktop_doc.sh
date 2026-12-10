#!/usr/bin/env bash
set -euo pipefail
joycon_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
doc="$joycon_root/docs/PiPER机器人宿主机工程说明.html"
desktop=''
if command -v xdg-user-dir >/dev/null 2>&1; then
    desktop="$(xdg-user-dir DESKTOP 2>/dev/null || true)"
fi
desktop="${desktop:-${HOME:?}/Desktop}"
mkdir -p -- "$desktop"
# Existing installations use the legacy desktop basename. Reuse a link to this document.
for name in PiPER_JoyCon操作手册.html PiPER_JoyCon操作手册_工作空间.html PiPER机器人宿主机工程说明.html PiPER机器人宿主机工程说明_工作空间.html; do
    target="$desktop/$name"
    if [[ -L "$target" && "$target" -ef "$doc" ]]; then
        if [[ "${1:-}" != --quiet ]]; then printf '工程说明 %s\n' "$target"; fi
        exit 0
    fi
done
for name in PiPER机器人宿主机工程说明.html PiPER机器人宿主机工程说明_工作空间.html; do
    target="$desktop/$name"
    if [[ ! -e "$target" && ! -L "$target" ]]; then
        ln -s -- "$doc" "$target"
        if [[ "${1:-}" != --quiet ]]; then printf '工程说明 %s\n' "$target"; fi
        exit 0
    fi
done
printf '桌面已有同名文件。工程说明 %s\n' "$doc" >&2
exit 1
