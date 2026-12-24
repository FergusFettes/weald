#!/usr/bin/env bash
export LANDSIM=/work/landsim
cd /work/weald
EDGES=bench_box/edges/edges.json uv run --no-sync --with "zarr>=3" python -I bench_box/national.py '{"label": "gb4_size_mortality", "far": false, "resume": true, "n_bins": 10, "dtype": "float32", "dispersal": "two_dt", "support_m": 12000.0, "disperse_method": "fft"}' > bench_box/gb4_size_mortality.log 2>&1
tail -1 bench_box/gb4_size_mortality.log | cut -c1-300
bash bench_box/night6.sh
