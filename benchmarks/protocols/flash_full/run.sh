#!/usr/bin/env bash
# Run the generated GPU adapter and the original example's mixed CPU/GPU path.
set -euo pipefail
cd "$(dirname "$0")/../build/flash_full"
sizes=(10 12 14 16 18 20 22)
modes=(proof native)
reps=${1:-3}
case "$reps" in
  3) suffix= ;;
  9) suffix=9 ;;
  compare) modes=(compare); reps=0; suffix= ;;
  *) echo 'usage: bash run.sh [3|9|compare]' >&2; exit 2 ;;
esac
work=$(mktemp -d ./run.XXXXXX)
echo "Staging FlashProve measurements in $work" >&2
for mode in "${modes[@]}"; do
    dest="$mode$suffix"
    (
        if [[ -n ${GPU_LOCK:-} ]]; then
            exec 9>> "$GPU_LOCK"
            flock -w 300 9
        fi
        date -u +"%FT%T.%3NZ $mode begin" > "$work/$dest.time"
        ./bench "$mode" "$reps" "${sizes[@]}" > "$work/$dest.csv" 2> "$work/$dest.log"
        date -u +"%FT%T.%3NZ $mode end" >> "$work/$dest.time"
    )
    if [[ $mode == compare ]]; then
        grep '^FlashProve verified bit-identical' "$work/$dest.log" > "$work/crosscheck.log"
        [[ $(wc -l <"$work/crosscheck.log") == ${#sizes[@]} ]]
        cp "$work/crosscheck.log" .
        cat crosscheck.log >&2
        continue
    fi
    [[ $(wc -l <"$work/$dest.csv") == $((7*reps)) ]]
    [[ $(grep -c " rep .* verified " "$work/$dest.log") == $((7*(reps+1))) ]]
    [[ $(grep -c "rejected tampered proof" "$work/$dest.log") == 7 ]]
    if [[ $mode == proof ]]; then
        [[ $(grep -c "rejected wrong public output" "$work/$dest.log") == 7 ]]
    fi
    cp "$work/$dest".{csv,log,time} .
    cat "$dest.time" >&2
done
