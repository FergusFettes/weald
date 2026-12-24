#!/usr/bin/env bash
export LANDSIM=/work/landsim EDGES=bench_box/edges/edges.json
bash bench_box/strip_far.sh
for a in '{"label": "gb_far_off", "far": false}' '{"label": "gb_logsech", "far": "logsech"}'; do
  uv run --no-sync --with "zarr>=3" python -I bench_box/national.py "$(echo "$a" | sed 's/}$/, "n_bins": 10, "dtype": "float32"}/')" 2>&1 | grep -E '^\{"(label|blocks)|Error' | tail -2
done
bash bench_box/bridge.sh
