#!/usr/bin/env bash
# One verified warmup plus three separately timed proofs for every size.
set -euo pipefail
cd "$(dirname "$0")/../.."
build=$PWD/benchmarks/protocols/build
mkdir -p "$build/final"
stage=$(mktemp -d "$build/final/sweep.XXXXXX")
echo "Staging results in $stage" >&2
sizes=(10 12 14 16 18 20 22)
export RAYON_NUM_THREADS=8 TRIALS=3
export LD_LIBRARY_PATH="$PWD/benchmarks/sumcheck/build/deps:${CUDA_HOME:-/sw/apps/cuda/12.8}/lib64:${LD_LIBRARY_PATH:-}"
unset BLITZAR_BACKEND
lock=${GPU_LOCK:-/tmp/zk-protocols-h100-${SLURM_JOB_ID:-local}.lock}
# run_case acquires the lock on behalf of each child, including the SQL prover.
unset GPU_LOCK
run_case() (
    label=$1
    shift
    exec 9>> "$lock"
    flock -w 300 9
    date -u +"%FT%T.%3NZ $label begin" | tee -a "$stage/intervals.txt"
    nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv >> "$stage/gpu.log"
    nvidia-smi --query-compute-apps=used_memory --format=csv >> "$stage/gpu.log"
    "$@" > "$stage/$label.csv" 2> "$stage/$label.log"
    date -u +"%FT%T.%3NZ $label end" | tee -a "$stage/intervals.txt"
    test "$(wc -l < "$stage/$label.csv")" -eq 21
    test "$(grep -c ' rep .* verified ' "$stage/$label.log")" -eq 28
    test "$(grep -c ' rejected ' "$stage/$label.log")" -ge 7
    tail -3 "$stage/$label.csv"
)
run_case flash "$build/flash_full/bench" proof 3 "${sizes[@]}"
run_case tensor "$build/tensor_full/tensor" "${sizes[@]}"
run_case flash_native "$build/flash_full/bench" native 3 "${sizes[@]}"
run_case sql_first "$build/sql_full/sql" first 3 "${sizes[@]}"
run_case sql "$build/sql_full/sql" all 3 "${sizes[@]}"
cp "$stage"/*.{csv,log,txt} "$build/final/"
