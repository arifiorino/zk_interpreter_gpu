#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../build/mega"
export LD_LIBRARY_PATH="${CUDA_HOME:-/sw/apps/cuda/12.8}/lib64:${LD_LIBRARY_PATH:-}"
sizes=(10 12 14 16 18 20 22)
work=$(mktemp -d ./run.XXXXXX)
echo "Staging MegaZK logs in $work" >&2
# Use one process per proof size to discard the per-circuit CUDA graph.
for k in "${sizes[@]}"; do
    ./mega proof 3 "$k" >"$work/proof_$k.log" 2>&1
    cat "$work/proof_$k.log" >>"$work/proof.log"
done
./mega primitives 5 "${sizes[@]}" >"$work/primitives.log" 2>&1
for op in proof primitives; do
    grep '^mega,' "$work/$op.log" >"$work/$op.csv"
    [[ $(grep -c '^MegaZK verified ' "$work/$op.log") == 28 ]]
done
[[ $(wc -l <"$work/proof.csv") == 42 && $(wc -l <"$work/primitives.csv") == 140 ]]
cp "$work"/{proof,primitives}.{csv,log} .
