#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
dir=benchmarks/protocols/build/primitives
mkdir -p "$dir"
cuda=${CUDA_HOME:-/sw/apps/cuda/12.8}
nvcc=("$cuda/bin/nvcc" -O3 -std=c++17 -arch=sm_90 --expt-relaxed-constexpr --extended-lambda)
ic=icicle/icicle
halo=halo2-gpu/halo2_proofs/cuda
compile(){
    local source=$1 out=$2
    shift 2
    if [[ ! -e $dir/$out.o || $source -nt $dir/$out.o ]]; then
        "${nvcc[@]}" "$@" -c "$source" -o "$dir/$out.o" >"$dir/$out.log" 2>&1 || { tail -30 "$dir/$out.log"; return 1; }
    fi
}
pids=()
for src in ntt/extern ntt/kernel_ntt msm/extern; do
    compile "$ic/src/$src.cu" "${src/\//_}" -I"$ic/include" -DFIELD_ID=1 -DCURVE_ID=1 -DCURVE=bn254 -DFIELD=bn254 &
    pids+=($!)
done
if [[ -n ${COMMON_INCLUDE:-} ]]; then
    for src in ntt multiexp; do
        compile "$halo/src/$src.cu" "halo_$src" -I"$COMMON_INCLUDE" -I"$halo/include" &
        pids+=($!)
    done
fi
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
