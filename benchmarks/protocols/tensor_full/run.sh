#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../build/tensor_full"
work=$(mktemp -d ./run.XXXXXX)
echo "Logs in $work" >&2
export TRIALS=${TRIALS:-3}
[[ $TRIALS =~ ^[1-9][0-9]?$ || $TRIALS == 100 ]] || exit 2
name=proof
if [[ $TRIALS != 3 ]]; then name=proof$TRIALS; fi
if [[ ${TENSOR_COMPACT:-0} == 1 ]]; then name=${name}_compact; fi
./tensor > "$work/$name.csv" 2> "$work/$name.log"
test "$(wc -l < "$work/$name.csv")" -eq "$((7*TRIALS))"
test "$(grep -c ' verified ' "$work/$name.log")" -eq "$((7*(TRIALS+1)))"
test "$(grep -c ' rejected ' "$work/$name.log")" -eq 7
grep '^window,' "$work/$name.log" > "$work/$name.windows"
test "$(wc -l < "$work/$name.windows")" -eq "$((7*(TRIALS+1)))"
cp "$work/$name.csv" "$work/$name.log" "$work/$name.windows" .
cat "$name.csv"
