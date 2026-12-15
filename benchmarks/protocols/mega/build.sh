#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
src="$PWD/benchmarks/protocols/mega"
out="$PWD/benchmarks/protocols/build/mega"
mkdir -p "$out"
work=$(mktemp -d "${TMPDIR:-/tmp}/zkmega.XXXXXX")
echo "Temporary MegaZK source and build tree in $work" >&2
git -C MegaZK archive 9729ad3a6a38211a8bf6c472ce02b64cd4bfa011 | tar -xf - -C "$work"
cd "$work"
export CUDA_HOME=${CUDA_HOME:-/sw/apps/cuda/12.8}
export PATH="$CUDA_HOME/bin:$PATH" CUDAARCHS=90
export RUSTUP_TOOLCHAIN=nightly-2023-11-28
export RUSTUP_HOME=${RUSTUP_HOME:-"$work/rustup"}
export CARGO_HOME=${CARGO_HOME:-"$work/cargo"}
export CARGO_NET_GIT_FETCH_WITH_CLI=true CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-12}
export RUSTFLAGS=-Awarnings
if ! rustup which rustc >/dev/null 2>&1; then
    rustup toolchain install "$RUSTUP_TOOLCHAIN" --profile minimal
fi
if [[ -z ${LIBCLANG_PATH:-} ]]; then
    python3 -m pip install --target "$work/clang" libclang==16.0.6
    export LIBCLANG_PATH="$work/clang/clang/native"
fi
export BINDGEN_EXTRA_CLANG_ARGS="-isystem $(gcc -print-file-name=include)"
sed -i "s|/usr/local/cuda-12.3|$CUDA_HOME|g" era-boojum-cuda/native/CMakeLists.txt
sed -i "s|/usr/local/cuda|$CUDA_HOME|g" era-cuda/cudart-sys/src/path.rs
cp "$src/bench.rs" plonky2/plonky2/src/bin/zk_protocols.rs
python3 "$src/instrument.py" "$work"
case ${1:-standard} in
    standard) name=mega ;;
    large|large_zero|large_sync|large_parallel)
        name="mega_$1"
        python3 "$src/large.py" "$work"
        mkdir -p plonky2/plonky2/src/bin/mega_lock
        cp "$src/mega_lock.rs" plonky2/plonky2/src/bin/mega_lock/mod.rs
        if [[ $1 == large_zero || $1 == large_sync || $1 == large_parallel ]]; then
            python3 "$src/zero.py" "$work"
        fi
        if [[ $1 == large_sync || $1 == large_parallel ]]; then
            python3 "$src/sync.py" "$work"
        fi
        if [[ $1 == large_parallel ]]; then
            python3 "$src/parallel.py" "$work"
        fi
        ;;
    *) echo 'Usage: build.sh [large|large_zero|large_sync|large_parallel]' >&2; exit 2 ;;
esac
# The vendored static CUDA objects are built without position-independent code.
cargo rustc --release --locked -p plonky2 --bin zk_protocols --features gpu -- -C link-arg=-no-pie
cp target/release/zk_protocols "$out/$name"
