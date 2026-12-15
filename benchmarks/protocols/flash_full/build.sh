#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
src=benchmarks/protocols/flash_full
out=benchmarks/protocols/build/flash_full
binary="$out/bench"
mode=${1:-all}
if [[ "$mode" == compact ]]; then
  binary="$out/bench_compact"
  out="$out/compact"
fi
mkdir -p "$out"
nvcc=${FLASH_NVCC:-benchmarks/sumcheck/build/flash-cuda/bin/nvcc}
if [[ ! -x "$nvcc" ]]; then nvcc=$(command -v nvcc); fi
bash FlashProve/prover/check_nvcc_version.sh "$nvcc"
cuda=$(dirname "$(realpath "$nvcc")")/..
blas=${CUBLAS_ROOT:-/sw/apps/cuda/12.8}
flags=(-O3 -std=c++17 -DBLK_FIELD=2 -DBLK_HASH=1 -I"$out" -IFlashProve/prover -IFlashProve/blocks)
if [[ "$mode" == compact ]]; then flags+=(-DFLASH_COMPACT); fi
if [[ "$mode" != host ]]; then
  python3 "$src/encoder.py" "$out/engine/encode_kernels.cuh"
  if [[ "$mode" == compact ]]; then python3 "$src/compact.py" "$out/engine"; fi
  "$nvcc" "${flags[@]}" -arch=sm_90 --default-stream per-thread --extended-lambda \
    -Xcompiler -fno-ipa-modref,-msha,-msse4.1,-mssse3 -DCCCL_DISABLE_NVTX \
    -I"$cuda/include" -I"$cuda/include/cccl" -I"$blas/include" \
    -c "$src/gpu.cu" -o "$out/gpu.o"
fi
if [[ "$mode" != gpu ]]; then
  python3 "$src/adapt.py" "$out/adapted_product.h"
  g++ "${flags[@]}" -fno-ipa-modref -msha -msse4.1 -mssse3 \
    -c "$src/bench.cpp" -o "$out/host.o"
  "$nvcc" -arch=sm_90 -o "$out/bench.new" "$out/host.o" "$out/gpu.o" \
    -L"$cuda/lib" -L"$cuda/lib/stubs" -L"$blas/lib64" -lcuda -lcublas -ldl \
    -Xlinker -rpath -Xlinker "$blas/lib64"
  mv -f "$out/bench.new" "$binary"
fi
