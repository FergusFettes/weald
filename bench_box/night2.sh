#!/usr/bin/env bash
export LANDSIM=/work/landsim
for a in '{"label": "gb2_far_off", "far": false}' '{"label": "gb2_logsech", "far": "logsech"}'; do
  EDGES=bench_box/edges/edges.json uv run --no-sync --with "zarr>=3" python -I bench_box/national.py "$(echo "$a" | sed 's/}$/, "n_bins": 10, "dtype": "float32", "dispersal": "two_dt", "support_m": 12000.0, "disperse_method": "fft"}/')" 2>&1 | grep -E '^\{"(label|blocks)|Error' | tail -2
done
EDGES=bench_box/edges_strip/edges.json bash bench_box/strip_far2.sh
