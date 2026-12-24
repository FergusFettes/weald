#!/usr/bin/env bash
# Transects on the joined run's rules and grid (weald 38ca347 in /work/weald, wold 2ffed8c): Channel to Cairngorms (sn) and
# Cardigan Bay to Suffolk (we), 20, 50 and 150 km wide, sides closed or fed from wn_full's frames; 10 shared classes, as wn_full.
cd /work/wold-run-2ffed8c
export XLA_PYTHON_CLIENT_PREALLOCATE=false
base='"years": 11700, "N": 25, "start": 11700, "seed_rain": 0.0, "state_copy": "compact", "edges": "/work/weald/bench_box/edges/edges.json", "mapground": {"held": 2}, "model": {"n_bins": 10, "bin_move": "share"}'
feed='"feed": {"frames": "/work/weald/bench_box/wn_full", "km": 5, "ca_min": 0.01}'
arm() {  # label bounds feed?; with labels as arguments, only those
  [ $# -gt 0 ] && [ -n "$ONLY" ] && [[ " $ONLY " != *" $1 "* ]] && return
  local a="{\"label\": \"$1\", $base, \"bounds\": $2${3:+, $feed}}"
  WOLD_OUT=/work/wold-open/out-box WOLD_RAW_PATH=/work/wold-open/out-box/raw OMP_NUM_THREADS=3 NUMBA_NUM_THREADS=3 \
    uv run --project /work/weald --no-sync --with-editable /work/wold-run-2ffed8c python -I /work/weald-tx/bench_box/wold_national.py "$a" \
    > /work/weald-tx/logs/$1.log 2>&1 &
}
mkdir -p /work/weald-tx/logs
ONLY="$*"
for w in 20 50 150; do
  sn="[$((305000 - w * 500)), 0, $((305000 + w * 500)), 860000]"
  we="[150000, $((255000 - w * 500)), 655000, $((255000 + w * 500))]"  # the store ends at 660 km east
  arm tx_sn${w}_closed "$sn"; arm tx_sn${w}_fed "$sn" 1
  arm tx_we${w}_closed "$we"; arm tx_we${w}_fed "$we" 1
done
wait
