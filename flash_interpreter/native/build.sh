#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
vendor=../vendor/flashprove
out=build
cxx=${CXX:-g++}
mode=${1:-cuda}
case "$mode" in
  cuda) ;;
  cpu|pascal) out="build/$mode" ;;
  *) echo 'usage: build.sh [cuda|cpu|pascal]' >&2; exit 2 ;;
esac
mkdir -p "$out"
flags=(-I. -std=c++17 -O3 -DBLK_FIELD=2 -DBLK_HASH=1 -I"$out" -I"$vendor/prover" -I"$vendor/blocks")
host_flags=(-fno-ipa-modref)
if [[ "$mode" == cuda ]]; then host_flags+=(-msha -msse4.1 -mssse3); fi
patch --batch -s -o "$out/product_public.h" "$vendor/blocks/toy/product.h" product.patch
if [[ "$mode" == cpu ]]; then
    mv "$out/product_public.h" "$out/product.h"
    "$cxx" "${flags[@]}" "${host_flags[@]}" -DFLASH_CPU_REFERENCE main.cpp -o "$out/flash_mul_cpu.new"
    mv "$out/flash_mul_cpu.new" build/flash_mul_cpu
    "$cxx" "${flags[@]}" "${host_flags[@]}" -DFLASH_CPU_REFERENCE poseidon_main.cpp -o "$out/flash_poseidon_cpu.new"
    mv "$out/flash_poseidon_cpu.new" build/flash_poseidon_cpu
    exit 0
fi
if [[ "$mode" == pascal ]]; then
    # CUDA 12.x kernels stay isolated from the newer upstream GPU engine.
    # The original GPU engine retains its separate compiler version check below.
    nvcc=${PASCAL_NVCC:-nvcc}
    if ! "$nvcc" --list-gpu-code | grep -Fx sm_61 >/dev/null; then
        echo 'Pascal requires an sm_61-capable compiler such as CUDA 12.6' >&2
        exit 2
    fi
    patch --batch -s -o "$out/product.h" "$out/product_public.h" product_pascal.patch
    mkdir -p "$out/engine" "$out/tree"
    patch --batch -s -o "$out/engine/engine_cpu_commit.h" "$vendor/blocks/engine/engine_cpu.h" engine_pascal.patch
    patch --batch -s -o "$out/engine/engine_cpu.h" "$out/engine/engine_cpu_commit.h" fold_pascal.patch
    patch --batch -s -o "$out/tree/tree.h" "$vendor/blocks/tree/tree.h" tree_pascal.patch
    patch --batch -s -o "$out/tree/opening.h" "$vendor/blocks/tree/opening.h" opening_pascal.patch
    "$nvcc" -O3 -std=c++17 -arch=sm_61 -ccbin "$cxx" -c pascal.cu -o "$out/pascal.o"
    "$nvcc" -O3 -std=c++17 -arch=sm_61 -ccbin "$cxx" -c pascal_encode.cu -o "$out/encode.o"
    "$nvcc" -O3 -std=c++17 -arch=sm_61 -ccbin "$cxx" -c pascal_merkle.cu -o "$out/merkle.o"
    "$nvcc" -O3 -std=c++17 -arch=sm_61 -ccbin "$cxx" -c pascal_coins.cu -o "$out/coins_device.o"
    "$nvcc" -O3 -std=c++17 -arch=sm_61 -ccbin "$cxx" -c pascal_fold.cu -o "$out/fold_device.o"
    "$nvcc" -O3 -std=c++17 -arch=sm_61 -ccbin "$cxx" -c pascal_form.cu -o "$out/form_device.o"
    "$cxx" "${flags[@]}" "${host_flags[@]}" -c pascal_fold.cpp -o "$out/fold.o"
    "$cxx" "${flags[@]}" "${host_flags[@]}" -c ../tests/pascal_folding.cpp -o "$out/fold_tests.o"
    "$cxx" "${flags[@]}" "${host_flags[@]}" -c pascal.cpp -o "$out/bridge.o"
    "$cxx" "${flags[@]}" "${host_flags[@]}" -c pascal_commit.cpp -o "$out/commit.o"
    "$cxx" "${flags[@]}" "${host_flags[@]}" -c pascal_coins.cpp -o "$out/coins.o"
    "$cxx" "${flags[@]}" "${host_flags[@]}" -c ../tests/pascal_commitments.cpp -o "$out/commit_tests.o"
    "$cxx" "${flags[@]}" "${host_flags[@]}" -c ../tests/pascal_coins.cpp -o "$out/coin_tests.o"
    "$cxx" "${flags[@]}" "${host_flags[@]}" -DFLASH_PASCAL -c main.cpp -o "$out/host.o"
    "$nvcc" -arch=sm_61 -ccbin "$cxx" --cudart static -Xcompiler=-static-libstdc++,-static-libgcc \
        "$out/host.o" "$out/bridge.o" "$out/commit.o" "$out/coins.o" "$out/commit_tests.o" "$out/coin_tests.o" \
        "$out/pascal.o" "$out/encode.o" "$out/merkle.o" "$out/coins_device.o" \
        "$out/fold.o" "$out/fold_tests.o" "$out/fold_device.o" "$out/form_device.o" -o "$out/flash_mul_pascal.new"
    mv "$out/flash_mul_pascal.new" build/flash_mul_pascal
    "$nvcc" -O3 -std=c++17 -arch=sm_61 -ccbin "$cxx" -c pascal_poseidon.cu -o "$out/poseidon_device.o"
    "$cxx" "${flags[@]}" "${host_flags[@]}" -DFLASH_PASCAL -c poseidon_main.cpp -o "$out/poseidon_host.o"
    "$nvcc" -arch=sm_61 -ccbin "$cxx" --cudart static -Xcompiler=-static-libstdc++,-static-libgcc \
        "$out/poseidon_host.o" "$out/poseidon_device.o" "$out/bridge.o" "$out/commit.o" "$out/coins.o" \
        "$out/pascal.o" "$out/encode.o" "$out/merkle.o" "$out/coins_device.o" \
        "$out/fold.o" "$out/fold_device.o" "$out/form_device.o" -o "$out/flash_poseidon_pascal.new"
    mv "$out/flash_poseidon_pascal.new" build/flash_poseidon_pascal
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
