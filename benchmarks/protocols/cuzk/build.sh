#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
build="$PWD/../build/cuzk"
mkdir -p "$build"
deps="$PWD/../../../cuZK/depends"
target=${1:-bench}
case "$target" in
    bench) source_file=bench.cu ;;
    proof|proof_large|proof_split) source_file=proof.cu ;;
    *) exit 2 ;;
esac
stage=$(mktemp -d "$build/link.XXXXXX")
# The native CSR prefix scan rounds the number of rows up to the launch
# size, and writes past the last row when the table has 2^w + 1 entries.
# Guard only the out-of-range lanes in a private copy of that header.
scan="$deps/libmatrix-cuda/transpose"
mkdir -p "$build/libmatrix-cuda/transpose"
cp "$scan/transpose_ell2csr.cuh" "$build/libmatrix-cuda/transpose/"
sed 's/pres->row_ptr\[widx\] =/if (widx < pres->row_ptr.size()) pres->row_ptr[widx] =/' \
    "$scan/transpose_ell2csr.cu" > "$build/libmatrix-cuda/transpose/transpose_ell2csr.cu"
# An exhausted serial arena normally prints and returns an invalid pointer.
# Trap in both device and host-launched paths before that pointer is used.
sed -e 's|#include "memory.cuh"|#include "libstl-cuda/memory.cuh"|' \
    -e '/printf("Memory allocation error/s/printf(.*);/{ & __trap(); }/' \
    "$deps/libstl-cuda/memory.cu" > "$stage/checked_memory.cu"
test "$(grep -c '__trap()' "$stage/checked_memory.cu")" -eq 2
gmp=${GMP_ROOT:-/sw/apps/gmp/6.3.0}
nvcc=${NVCC:-/sw/apps/cuda/12.8/bin/nvcc}
flags=(-std=c++17 -O3 -arch=sm_90 -rdc=true --extended-lambda -diag-suppress=20012 -include "$PWD/legacy.cuh" -I"$build" -I"$deps" -I"$scan" -I"$gmp/include")
case "$target" in
    proof_large) flags+=(-DCUZK_RECYCLE_WORKSPACE) ;;
    proof_split) flags+=(-DCUZK_SPLIT_PRIVATE) ;;
esac
inputs=("$stage/checked_memory.cu" "$deps/libff-cuda/common/utils.cu" "$deps/libff-cuda/mini-mp-cuda/mini-mp-cuda.cu" "$source_file")
pids=()
objects=()
for src in "${inputs[@]}"; do
    obj="$build/${src##*/}.o"
    if [[ "$src" == "$source_file" || "$src" == "$stage/"* ]]; then
        obj="$stage/${src##*/}.o"
    fi
    objects+=("$obj")
    if [[ ! -f "$obj" || "$src" -nt "$obj" || legacy.cuh -nt "$obj" || "${REBUILD:-0}" == 1 ]]; then
        "$nvcc" "${flags[@]}" -c "$src" -o "$obj" &
        pids+=("$!")
    fi
done
for pid in "${pids[@]}"; do wait "$pid"; done
"$nvcc" -O3 -arch=sm_90 -rdc=true "${objects[@]}" -L"$gmp/lib" -Xlinker -rpath -Xlinker "$gmp/lib" -lgmp -o "$stage/$target"
mv -f "$stage/$target" "$build/$target"
