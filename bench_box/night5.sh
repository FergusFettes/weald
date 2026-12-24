#!/usr/bin/env bash
export LANDSIM=/work/landsim
until grep -q '"label": "gb3_far_off"' bench_box/gb3_far_off.log 2>/dev/null || grep -q 'Error' bench_box/gb3_far_off.log 2>/dev/null; do sleep 60; done
EDGES=bench_box/edges/edges.json uv run --no-sync --with "zarr>=3" python -I bench_box/national.py '{"label": "gb4_size_mortality", "far": false, "resume": true, "n_bins": 10, "dtype": "float32", "dispersal": "two_dt", "support_m": 12000.0, "disperse_method": "fft"}' > bench_box/gb4_size_mortality.log 2>&1; tail -2 bench_box/gb4_size_mortality.log | cut -c1-300
