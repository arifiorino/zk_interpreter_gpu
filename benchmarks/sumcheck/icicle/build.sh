#!/usr/bin/env bash
# Optional external comparison, separate from the pinned ICICLE submodule.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build/icicle4
cd build
fetch() {
    if [[ ! -f "$1" ]]; then
        curl -fsSL --retry 2 "$2" -o "$1.part"
        printf '%s  %s\n' "$3" "$1.part" | sha256sum -c -
        mv "$1.part" "$1"
    fi
    printf '%s  %s\n' "$3" "$1" | sha256sum -c -
}
fetch icicle-src.tar.gz https://github.com/ingonyama-zk/icicle/archive/refs/tags/v4.0.0.tar.gz \
    29a455fd57d2d6ee197c8bce6d21d5a3983801727e62043f484c10ed0f71ed3f
fetch icicle.tar.gz https://github.com/ingonyama-zk/icicle/releases/download/v4.0.0/icicle_4_0_0-ubuntu20-cuda122.tar.gz \
    06dabb9955d62538807c1760049c0ea9be635ebc7b19a0da15826a4c4dfb93e9
tar -xzf icicle-src.tar.gz icicle-4.0.0/icicle
tar -xzf icicle.tar.gz --strip-components=1 -C icicle4 \
    icicle/lib/backend/cuda icicle/lib/backend/goldilocks
cmake -S icicle-4.0.0/icicle -B icicle4/compile -DFIELD=goldilocks \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PWD/icicle4"
cmake --build icicle4/compile --target install -j8
"${CXX:-g++}" -std=c++17 -O3 -Iicicle-4.0.0/icicle/include ../icicle/bench.cpp \
    -o icicle -Licicle4/lib -Wl,-rpath,'$ORIGIN/icicle4/lib' \
    -licicle_field_goldilocks -licicle_hash -licicle_device -ldl -pthread
