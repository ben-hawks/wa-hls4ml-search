#!/bin/bash
# Unpack pre-generated model batches into the repo root, where the campaigns
# expect them (<name>/<batch>.json). The unpacked folders are not committed.
#
#   models/unpack.sh                 # every archive
#   models/unpack.sh conv1d_models   # one
#
# A folder that is already there is left alone.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$HERE")"
cd "$HERE"
[ "$#" -gt 0 ] || set -- $(ls *.tar.xz | sed 's/\.tar\.xz$//')
for name in "$@"; do
    name="${name%/}"
    [ -f "$name.tar.xz" ] || { echo "unpack: no models/$name.tar.xz (have: $(ls *.tar.xz | sed 's/\.tar\.xz$//' | tr '\n' ' '))" >&2; exit 2; }
    if [ -d "$REPO/$name" ]; then
        echo "$name: already unpacked"
        continue
    fi
    grep " $name.tar.xz\$" SHA256SUMS | sha256sum --check --quiet
    tmp="$(mktemp -d "$REPO/.unpack_$name.XXXXXX")"
    tar -xJf "$name.tar.xz" -C "$tmp"
    mv "$tmp/$name" "$REPO/$name"
    rmdir "$tmp"
    echo "$name: $(ls "$REPO/$name" | wc -l) files"
done
