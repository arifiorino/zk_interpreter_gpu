#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
build=benchmarks/sumcheck/build
mkdir -p "$build"
# The header also defines unrelated layer kernels that need cp_prove's model,
# memory manager and BLAS context. Extract the sumcheck definitions unchanged.
sed -n '1,2p; /^\/\/ A warp.s sum by shuffles/,/^\/\/ A claim.s factor for one index group/p' \
    FlashProve/prover/head/claims_lib.cuh > "$build/flash_csumcheck.cuh"
nvcc=${FLASH_NVCC:-"$build/flash-cuda/bin/nvcc"}
if [[ ! -x "$nvcc" ]]; then nvcc=$(command -v nvcc); fi
bash FlashProve/prover/check_nvcc_version.sh "$nvcc"
cuda=$(dirname "$(realpath "$nvcc")")/..
"$nvcc" -O3 -std=c++17 -arch=sm_90 --extended-lambda --default-stream per-thread \
    -Xcompiler -fno-ipa-modref,-msha,-msse4.1,-mssse3 -DCCCL_DISABLE_NVTX \
    -DDIGEST_WORDS=8 -DBLK_FIELD=2 -IFlashProve/prover -IFlashProve/blocks -I"$build" \
    benchmarks/sumcheck/flash/bench.cu -o "$build/flash" \
    -I"$cuda/include" -I"$cuda/include/cccl" -L"$cuda/lib" -L"$cuda/lib/stubs" -lcuda -ldl
