#!/usr/bin/env bash
# Optional full upstream checkouts; never run SDKs, make install, or pip here.
set -euo pipefail
JOYCON_UPSTREAM_ROOT=/home/minghuaz/pan1/upstream_full
mkdir -p "$JOYCON_UPSTREAM_ROOT"
fetch_pinned() {
    local repo="$1" commit="$2" target="$JOYCON_UPSTREAM_ROOT/$1"
    if [[ -e "$target" ]]; then
        if [[ ! -d "$target/.git" ]]; then
            printf 'Refusing to overwrite existing directory: %s\n' "$target" >&2
            return 4
        fi
        if [[ "$(git -C "$target" remote get-url origin)" != "https://github.com/box2ai-robotics/$repo.git" ]]; then
            printf 'Unexpected origin: %s\n' "$target" >&2
            return 4
        fi
        if [[ -n "$(git -C "$target" status --porcelain)" ]]; then
            printf 'Refusing to modify a dirty checkout: %s\n' "$target" >&2
            return 4
        fi
    else
        git -c core.hooksPath=/dev/null init "$target"
        git -C "$target" remote add origin "https://github.com/box2ai-robotics/$repo.git"
    fi
    git -C "$target" -c credential.helper= -c core.hooksPath=/dev/null fetch --depth 1 origin "$commit"
    git -C "$target" -c core.hooksPath=/dev/null checkout --detach "$commit"
    git -C "$target" rev-parse HEAD
}
fetch_pinned rebot-joycon dd9797518609c3d3336734581fac6ee0d7ffdc1b
fetch_pinned joycon-robotics 3e37ebfdf1db88fe4ecaa7018ae9c8c49efcde0e
