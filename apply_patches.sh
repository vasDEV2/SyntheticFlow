#!/usr/bin/env bash
# Apply this kit's patches to a clone of Dream2Flow (upstream: github.com/KDharmarajanDev/Dream2Flow).
#   bash apply_patches.sh /path/to/Dream2Flow
set -e
D2F=${1:?path to your Dream2Flow clone}
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$D2F"
for p in "$HERE"/patches/*.patch; do
    if git apply --check "$p" 2>/dev/null; then git apply "$p" && echo "applied   $(basename "$p")"
    elif git apply --reverse --check "$p" 2>/dev/null; then echo "already in $(basename "$p")"
    else echo "FAILED    $(basename "$p")"; exit 1; fi
done
