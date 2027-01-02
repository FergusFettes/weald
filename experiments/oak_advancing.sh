#!/bin/bash
# Building #9. One GPU, one arm at a time. Keep raw rows for the short-start check.
set -eu
export NUMBA_NUM_THREADS=32
uv sync --frozen
python_gpu() {
    uv run --no-sync --with 'jax[cuda12]==0.12.2' python "$@"
}
python_gpu -c 'import jax; print(jax.devices()); assert jax.default_backend() == "gpu"'
run_arm() {
    echo "$1 $2"
    python_gpu experiments/oak_edge.py "$1" "$2" 600 --current > "$SWARM_JOB_SUMMARY/$1-$2.csv"
}
for wood in lakes nobeech; do
    for rule in gales_edge gales edge_oak edge_others; do
        run_arm "$wood" "$rule"
    done
done
for arm in wind_off wind_low wind_high; do
    run_arm edge "$arm"
done
