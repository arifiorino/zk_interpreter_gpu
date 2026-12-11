# TensorZKP: Repurposing GPU Tensor Cores for High-Performance Zero-Knowledge Proofs

TensorZKP is a high-performance library designed to accelerate Zero-Knowledge Proof (ZKP) primitives by repurposing NVIDIA Tensor Cores. By leveraging hardware-accelerated matrix-multiply units, this project optimizes the bottleneck operations in ZKP systems.

## Migration Objective

The current core compute logic in `include/spmm/wgspmm` is optimized for **sm_90a** (Hopper H100/H800) using Warpgroup-level instructions. To increase accessibility and support for upcoming consumer and enterprise hardware, we are refactoring the kernels to use Warp-level **MMA** instructions.

## Prerequisites

* **GPU**: NVIDIA `sm_90a` (Hopper H100/H800)
* **CUDA Toolkit**: 12.6 or higher
* **CMake**: 3.20+
* **Dependencies** (auto-fetched via CPM):
  * [glog](https://github.com/google/glog) 0.7.1
  * [Google Benchmark](https://github.com/google/benchmark) 1.9.1
  * [CUTLASS](https://github.com/NVIDIA/cutlass) 3.8.0
  * [GoogleTest](https://github.com/google/googletest) 1.15.2

## Compilation Environment

A prebuilt image is published on Docker Hub at **[`tao130043/tensorntt:v5`](https://hub.docker.com/r/tao130043/tensorntt)**. It ships CUDA 12.6+, CMake, OpenSSL headers, and everything else needed to compile the project — you do not need to install the toolchain on the host.

Pull the image and start the container with the repo mounted at `/app` (the working directory all scripts assume):

```bash
# 1. Pull the prebuilt image
docker pull tao130043/tensorntt:v5

# 2. Launch a long-lived container named `cuda-dev-env`
docker run -d --name cuda-dev-env --gpus all \
    -v "$(pwd)":/app -w /app \
    tao130043/tensorntt:v5 sleep infinity

# 3. (Optional) open an interactive shell inside the container
docker exec -it cuda-dev-env bash
```

## Build

Configure once, then build all targets (or a single benchmark):

```bash
# Configure
docker exec -w /app cuda-dev-env cmake -S . -B build -DCMAKE_BUILD_TYPE=Release

# Build everything
docker exec -w /app cuda-dev-env cmake --build build -j$(nproc)

# Or build a single benchmark target
docker exec -w /app cuda-dev-env cmake --build build -j$(nproc) --target bench_inner_product
```

## Running Benchmarks

Benchmark binaries are emitted to [`build/benchmark/`](build/benchmark/). Run them inside the container:

```bash
# Inner product
docker exec -w /app cuda-dev-env ./build/benchmark/bench_inner_product
# Scalar-vector multiplication
docker exec -w /app cuda-dev-env ./build/benchmark/bench_scalar_vector_mul
# Degree-2 sumcheck
docker exec -w /app cuda-dev-env ./build/benchmark/bench_sumcheck_d2
# Encoder
docker exec -w /app cuda-dev-env ./build/benchmark/bench_encoder
# End-to-end proof
docker exec -w /app cuda-dev-env ./build/benchmark/bench_proof
```

Each binary uses [Google Benchmark](https://github.com/google/benchmark), so the standard flags work (`--benchmark_filter=<regex>`, `--benchmark_out=<path>`, `--benchmark_out_format=json`, etc.).
