#!/usr/bin/env bash
export LANDSIM=/work/landsim
uv run --no-sync --with "zarr>=3" python -I bench_box/land_path.py 2>&1 | grep -E '^\{|Error' > bench_box/land_path.jsonl; grep -c . bench_box/land_path.jsonl
EDGES=bench_box/edges/edges.json uv run --no-sync --with "zarr>=3" python -I bench_box/national.py '{"label": "gb3_far_off", "far": false, "resume": true, "n_bins": 10, "dtype": "float32", "dispersal": "two_dt", "support_m": 12000.0, "disperse_method": "fft"}' > bench_box/gb3_far_off.log 2>&1; tail -3 bench_box/gb3_far_off.log | cut -c1-300
for m in wind jay thrush; do uv run --no-sync python -I bench_box/far_set.py set $m bench_box/far_targets/$m.json 2>&1 | grep -E '^\{|Error' | tail -14; done
