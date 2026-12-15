#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
out="$PWD/benchmarks/protocols/build/sql_full"
deps="$PWD/benchmarks/sumcheck/build/deps"
export RAYON_NUM_THREADS=8
export LD_LIBRARY_PATH="$deps:${CUDA_HOME:-/sw/apps/cuda/12.8}/lib64:${LD_LIBRARY_PATH:-}"
unset BLITZAR_BACKEND
reps=${REPS:-3}
if [[ ! $reps =~ ^[1-9][0-9]*$ ]]; then
    echo 'Expected REPS to be a positive integer' >&2
    exit 2
fi
suffix=
if [[ $reps != 3 ]]; then suffix=$reps; fi
read -r -a sizes <<< "${SIZES:-10 12 14 16 18 20 22}"
count=${#sizes[@]}
if (( count == 0 )); then echo 'Expected one or more sizes' >&2; exit 2; fi
for k in "${sizes[@]}"; do
    if [[ ! $k =~ ^[1-9][0-9]+$ ]]; then
        echo 'Expected SIZES to be space-separated log2 sizes of at least 10' >&2
        exit 2
    fi
done
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv >&2
stage=$(mktemp -d "$out/run.XXXXXX")
echo "Staging new Proof of SQL samples in $stage" >&2
if [[ $# == 0 ]]; then set -- all first; fi
for mode in "$@"; do
    case "$mode" in
        all) name="proof$suffix" ;;
        first) name="proof_first$suffix" ;;
        *) echo 'Expected all or first' >&2; exit 2 ;;
    esac
    "$out/sql" "$mode" "$reps" "${sizes[@]}" > "$stage/$name.csv" 2> "$stage/$name.log"
    [[ $(grep -c 'verified' "$stage/$name.log") -eq $((count*(reps+1))) ]]
    [[ $(grep -c 'rejected wrong first product' "$stage/$name.log") -eq $count ]]
    [[ $(wc -l < "$stage/$name.csv") -eq $((count*reps)) ]]
    grep '^window,' "$stage/$name.log" > "$stage/$name.windows"
    [[ $(wc -l < "$stage/$name.windows") -eq $((count*(reps+1))) ]]
    # Keep custom-size runs separate from the original sensitivity data.
    if [[ -z ${SIZES:-} ]]; then
        cp "$stage/$name.windows" "$stage/$name.csv" "$stage/$name.log" "$out/"
    fi
done
