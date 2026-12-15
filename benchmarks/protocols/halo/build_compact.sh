#!/usr/bin/env bash
# Build in a separate working tree and keep the standard binary untouched.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p ../build/halo
work=${HALO_COMPACT_BUILD_DIR:-$(mktemp -d /tmp/zk-halo-compact.XXXXXX)}
mkdir -p "$work"
work=$(realpath "$work")
export CARGO_HOME=${HALO_CARGO_HOME:-"$work/cargo"}
export CARGO_TARGET_DIR="$work/target"
export CUDA_HOME=${CUDA_HOME:-/sw/apps/cuda/12.8}
export CUDA_PATH="$CUDA_HOME" CUDA_ARCH=90 PATH="$CUDA_HOME/bin:$PATH"
export LIBRARY_PATH="$CUDA_HOME/lib64:$CUDA_HOME/lib64/stubs:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export CARGO_PROFILE_RELEASE_LTO=false CARGO_NET_GIT_FETCH_WITH_CLI=true CARGO_BUILD_JOBS=12
echo "Compact Halo2 build in $work" >&2
python3 instrument.py "$work" gpu
python3 compact.py "$work"
cargo +nightly build --release --manifest-path "$work/gpu/halo2_proofs/Cargo.toml" \
    --bin multiply --features bench-gpu
cp "$CARGO_TARGET_DIR/release/multiply" ../build/halo/halo_gpu_compact.new
mv ../build/halo/halo_gpu_compact.new ../build/halo/halo_gpu_compact
