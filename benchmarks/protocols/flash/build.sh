#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
dir=benchmarks/protocols/build/primitives
mkdir -p "$dir"
nvcc=${FLASH_NVCC:-benchmarks/sumcheck/build/flash-cuda/bin/nvcc}
if [[ ! -x "$nvcc" ]]; then nvcc=$(command -v nvcc); fi
bash FlashProve/prover/check_nvcc_version.sh "$nvcc"
cuda=$(dirname "$(realpath "$nvcc")")/..
"$nvcc" -O3 -std=c++17 -arch=sm_90 --extended-lambda --default-stream per-thread \
    -Xcompiler -fno-ipa-modref,-msha,-msse4.1,-mssse3 -DCCCL_DISABLE_NVTX \
    -DDIGEST_WORDS=8 -DBLK_FIELD=2 -IFlashProve/prover -IFlashProve/blocks \
    benchmarks/protocols/flash/bench.cu -o "$dir/flash" \
    -I"$cuda/include" -I"$cuda/include/cccl" -L"$cuda/lib" -L"$cuda/lib/stubs" -lcuda -ldl
