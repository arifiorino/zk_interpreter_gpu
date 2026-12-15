#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
vendor=../vendor/flashprove
out=build
cxx=${CXX:-g++}
mode=${1:-cuda}
case "$mode" in
  cuda) ;;
  cpu) out=build/cpu ;;
  *) echo 'usage: build.sh [cuda|cpu]' >&2; exit 2 ;;
esac
mkdir -p "$out"
flags=(-std=c++17 -O3 -DBLK_FIELD=2 -DBLK_HASH=1 -I"$out" -I"$vendor/prover" -I"$vendor/blocks")
host_flags=(-fno-ipa-modref -msha -msse4.1 -mssse3)
patch --batch -s -o "$out/product_public.h" "$vendor/blocks/toy/product.h" product.patch
if [[ "$mode" == cpu ]]; then
    mv "$out/product_public.h" "$out/product.h"
    "$cxx" "${flags[@]}" "${host_flags[@]}" -DFLASH_CPU_REFERENCE main.cpp -o "$out/flash_mul_cpu.new"
    mv "$out/flash_mul_cpu.new" build/flash_mul_cpu
    exit 0
fi
nvcc=${FLASH_NVCC:-nvcc}
bash "$vendor/prover/check_nvcc_version.sh" "$nvcc"
cuda=$(dirname "$(dirname "$(realpath "$(command -v "$nvcc")")")")
blas=${CUBLAS_ROOT:-$cuda}
mkdir -p "$out/engine"
# Match the original scratch allocation for codewords longer than 2^24.
patch --batch -s -o "$out/engine/encode_kernels.cuh" "$vendor/prover/engine/encode_kernels.cuh" active_rows.patch
patch --batch -s -o "$out/product.h" "$out/product_public.h" product_gpu.patch
"$nvcc" "${flags[@]}" -arch=sm_90 --default-stream per-thread --extended-lambda \
    -Xcompiler -fno-ipa-modref,-msha,-msse4.1,-mssse3 -DCCCL_DISABLE_NVTX \
    -I"$cuda/include" -I"$cuda/include/cccl" -I"$blas/include" -c accelerator.cu -o "$out/gpu.o"
"$cxx" "${flags[@]}" "${host_flags[@]}" -c main.cpp -o "$out/host.o"
"$nvcc" -arch=sm_90 "$out/host.o" "$out/gpu.o" -o "$out/flash_mul.new" \
    -L"$cuda/lib64" -L"$cuda/lib" -L"$cuda/lib64/stubs" -L"$cuda/lib/stubs" \
    -L"$blas/lib64" -lcuda -lcublas -ldl -Xlinker -rpath -Xlinker "$blas/lib64"
mv "$out/flash_mul.new" "$out/flash_mul"
