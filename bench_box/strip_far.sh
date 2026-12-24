#!/usr/bin/env bash
export LANDSIM=/work/landsim EDGES=bench_box/edges/edges.json
for a in '{"label": "sfar_off", "far": false}' '{"label": "sfar_logsech", "far": "logsech"}' '{"label": "sfar_exppow", "far": "exppow"}' '{"label": "sfar_logsech_dec", "far": "logsech", "period": 10}'; do
  uv run --no-sync --with "zarr>=3" python -I bench_box/national.py "$(echo "$a" | sed 's/}$/, "window": [0, 310, 1300, 60], "block": [1300, 60], "n_bins": 10, "dtype": "float32"}/')" 2>&1 | grep -E '^\{"label|Error' | tail -1
done
