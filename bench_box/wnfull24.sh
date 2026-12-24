#!/usr/bin/env bash
export NUMBA_NUM_THREADS=24 OMP_NUM_THREADS=24 OPENBLAS_NUM_THREADS=24
cd /work/wold-run-2ffed8c
WOLD_OUT=/work/wold-open/out-box WOLD_RAW_PATH=/work/wold-open/out-box/raw uv run --project /work/weald --no-sync --with-editable /work/wold-run-2ffed8c python -I /work/weald/bench_box/wold_national.py '{"label": "wn_full", "years": 11700, "N": 25, "start": 11700, "seed_rain": 0.0, "state_copy": "compact", "edges": "/work/weald/bench_box/edges/edges.json", "mapground": {"held": 2}, "resume": true}' > /work/weald/bench_box/wn_full.log 2>&1
tail -3 /work/weald/bench_box/wn_full.log | cut -c1-400
