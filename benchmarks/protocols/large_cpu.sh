#!/usr/bin/env bash
# Run the eight-thread reference separately. Increase parallelism only in setup.
set -euo pipefail
if [[ -n ${PROTOCOL_RUN_DIR:-} ]]; then
    PROTOCOL_RUN_DIR=$(realpath -m "$PROTOCOL_RUN_DIR")
fi
cd "$(dirname "$0")/build"
out=${PROTOCOL_RUN_DIR:-large}
mkdir -p "$out"
export RAYON_NUM_THREADS=8 HALO_SETUP_THREADS=${HALO_SETUP_THREADS:-24}
unset HALO_PUBLIC
for k in "$@"; do
    dir=$(mktemp -d "$out/halo_cpu-$k.XXXXXX")
    trials=${TRIALS:-3}
    echo "halo_cpu $k $trials $(date +%s.%N) 0" > "$dir/start"
    echo "$dir" >&2
    TRIALS=$trials halo/halo_cpu "$k" > "$dir/data.csv" 2> "$dir/verify.log"
    echo "0 $(date +%s.%N)" > "$dir/end"
    tail -2 "$dir/data.csv"
done
