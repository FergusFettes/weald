#!/usr/bin/env bash
for kw in '{}' '{"dispersal": "two_dt", "support_m": 12000.0}'; do uv run --no-sync --with "zarr>=3" python -I bench_box/compile.py "$kw" 2>&1 | grep -E '^\{|Error' | tail -1; done
