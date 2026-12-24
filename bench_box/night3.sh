#!/usr/bin/env bash
uv run --no-sync --with "zarr>=3" python -I bench_box/compile.py '{"dispersal": "two_dt", "support_m": 12000.0, "disperse_method": "fft"}' 2>&1 | grep -E '^\{|Error' | tail -1
bash bench_box/night2.sh
for m in wind jay thrush; do uv run --no-sync python -I bench_box/far_set.py set $m bench_box/far_targets/$m.json 2>&1 | grep -E '^\{|Error' | tail -14; done
