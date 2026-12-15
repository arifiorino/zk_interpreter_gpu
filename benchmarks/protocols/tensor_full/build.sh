#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p ../build/tensor_full
nvcc=${NVCC:-../../sumcheck/build/flash-cuda/bin/nvcc}
if [[ ! -x "$nvcc" ]]; then nvcc=$(command -v nvcc); fi
cuda=$(dirname "$(realpath "$nvcc")")/..
"$nvcc" -std=c++17 -arch=sm_90 -O3 -Xcompiler=-fno-strict-aliasing \
    -I../../../TensorZKP/include -I"$cuda/include" -I"$cuda/include/cccl" \
    -L"$cuda/lib" -L"$cuda/lib/stubs" main.cu -o ../build/tensor_full/tensor.new
mv ../build/tensor_full/tensor.new ../build/tensor_full/tensor
