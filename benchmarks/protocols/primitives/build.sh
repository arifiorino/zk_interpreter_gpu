#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
dir=benchmarks/protocols/build/primitives
src=benchmarks/protocols/primitives
mkdir -p "$dir"
cuda=${CUDA_HOME:-/sw/apps/cuda/12.8}
rev=a6b4761ad9a098f3a166740d22ad60b96400cd65
if [[ ! -f $dir/backend.tar.gz ]]; then
    curl -fsSL --retry 2 "https://github.com/openvm-org/stark-backend/archive/$rev.tar.gz" -o "$dir/backend.tar.gz"
fi
echo "09d14e2560713ff02c0c9305302453720ba230e5030f1f4329fca49655d78ad7  $dir/backend.tar.gz" | sha256sum -c -
export COMMON_INCLUDE="$dir/stark-backend-$rev/crates/cuda-common/include"
if [[ ! -d $COMMON_INCLUDE ]]; then tar -xf "$dir/backend.tar.gz" -C "$dir"; fi
bash "$src/kernels.sh"
deps=benchmarks/sumcheck/build/deps
if [[ ! -f $deps/blitzar_api.h || ! -f $deps/libblitzar-linux-x86_64.so ]]; then
    bash benchmarks/sumcheck/blitzar/build.sh
fi
nvcc=("$cuda/bin/nvcc" -std=c++17 -O3 -arch=sm_90 --expt-relaxed-constexpr --extended-lambda
    -Iicicle/icicle/include -I"$COMMON_INCLUDE" -Ihalo2-gpu/halo2_proofs/cuda/include -I"$deps")
if [[ ${1:-all} != ntt ]]; then
    "${nvcc[@]}" "$src/msm.cu" "$dir/msm_extern.o" "$dir/halo_multiexp.o" -L"$deps" \
        -lblitzar-linux-x86_64 -Xlinker -rpath -Xlinker "$(realpath "$deps")" -o "$dir/msm"
fi
if [[ ${1:-all} != msm ]]; then
    "${nvcc[@]}" "$src/ntt.cu" "$dir/ntt_extern.o" "$dir/ntt_kernel_ntt.o" "$dir/halo_ntt.o" -o "$dir/ntt"
fi
