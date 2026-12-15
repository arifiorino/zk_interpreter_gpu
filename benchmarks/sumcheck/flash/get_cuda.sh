#!/usr/bin/env bash
# Optional. Assemble the CUDA compiler subset for hosts without CUDA 13.2 Update 2.
# SHA-256 digests from NVIDIA's compute/cuda/redist/redistrib_13.2.2.json.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build/flash-cuda
cd build/flash-cuda
get_archive() {
    local file="$1-linux-x86_64-13.2.86-archive.tar.xz"
    curl -fsSL --retry 2 "https://developer.download.nvidia.com/compute/cuda/redist/$1/linux-x86_64/$file" -o "$file"
    echo "$2  $file" | sha256sum -c -
    tar -xf "$file" --strip-components=1
}
get_archive cuda_nvcc b04e5ca5b41f8b5629ce5f16930920e6af437f32c9777fcb67e0361f732b6f43
get_archive libnvvm 029fc2a43904a2208a83dfd5834c4c343394d1117279f849863ae94208a88b8a
get_archive cuda_crt 174ad29ab90c9301bd25f32f935345e65f19fbb0f39c15788daae25b0e924892
get_archive cuda_cccl a14f52d5cc8a00a22bccd6c0ab6b1427c7dde7e8251adf321e768a7fc47bb2a5
get_archive cuda_cudart d6be2b3546fa93e5dec9e3d118d31f9540d0b7af5319ee3c6726f202dfc5b5d4
get_archive cuda_culibos 2e17d411a8b337768691ce6289a558b43e4baea9187552b2d41c133ebebe09ac
