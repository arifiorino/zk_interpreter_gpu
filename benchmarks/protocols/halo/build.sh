#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p ../build/halo
work=${HALO_BUILD_DIR:-$(mktemp -d)}
export CARGO_HOME=${HALO_CARGO_HOME:-"$work/cargo"}
export CUDA_HOME=${CUDA_HOME:-/sw/apps/cuda/12.8}
export CUDA_PATH="$CUDA_HOME" CUDA_ARCH=90 PATH="$CUDA_HOME/bin:$PATH"
export LIBRARY_PATH="$CUDA_HOME/lib64:$CUDA_HOME/lib64/stubs:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export CARGO_PROFILE_RELEASE_LTO=false CARGO_NET_GIT_FETCH_WITH_CLI=true CARGO_BUILD_JOBS=12
echo "Temporary Halo2 copies and build files in $work" >&2
if [[ $# -eq 0 ]]; then set -- gpu cpu; fi
for mode in "$@"; do
    python3 instrument.py "$work" "$mode"
    opts=()
    if [[ $mode == gpu ]]; then
        export CARGO_TARGET_DIR="$work/target"
        opts=(--features bench-gpu)
    else
        export CARGO_TARGET_DIR="$work/target-cpu"
        opts=(--bin primitives)
    fi
    cargo +nightly build --release --manifest-path "$work/$mode/halo2_proofs/Cargo.toml" \
        --bin multiply "${opts[@]}"
    cp "$CARGO_TARGET_DIR/release/multiply" "../build/halo/halo_$mode.new"
    mv "../build/halo/halo_$mode.new" "../build/halo/halo_$mode"
    if [[ $mode == cpu ]]; then
        cp "$CARGO_TARGET_DIR/release/primitives" ../build/halo/halo_primitives
    fi
done
