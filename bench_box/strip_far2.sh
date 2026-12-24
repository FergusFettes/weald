#!/usr/bin/env bash
export LANDSIM=/work/landsim EDGES=bench_box/edges_strip/edges.json
for a in '{"label": "s2_off", "far": false}' '{"label": "s2_logsech", "far": "logsech"}' '{"label": "s2_exppow", "far": "exppow"}' '{"label": "s2_logsech_dec", "far": "logsech", "period": 10}'; do
  uv run --no-sync --with "zarr>=3" python -I bench_box/national.py "$(echo "$a" | sed 's/}$/, "window": [0, 310, 1300, 60], "block": [1300, 60], "n_bins": 10, "dtype": "float32", "dispersal": "two_dt", "support_m": 12000.0, "disperse_method": "fft"}/')" 2>&1 | grep -E '^\{"label|Error' | tail -1
done
