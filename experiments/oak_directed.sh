#!/bin/bash
# Building #9. Directed bird caching batch on one CUDA GPU.
# Usage: bash experiments/oak_directed.sh edge|woods
set -eu
PART="${1:?usage: oak_directed.sh edge|woods}"
export NUMBA_NUM_THREADS=32
uv sync --frozen
python_gpu() {
    uv run --no-sync --with 'jax[cuda12]==0.12.2' python "$@"
}
python_gpu -c 'import jax; print(jax.devices()); assert jax.default_backend() == "gpu"'
run_arm() {
    echo "$1 $2"
    python_gpu experiments/oak_directed.py "$1" "$2" 600 > "$SWARM_JOB_SUMMARY/$1-$2.csv"
}
if [ "$PART" = "edge" ]; then
    for arm in off \
               high high_light high_open \
               local_high local_high_light local_high_open \
               both_high both_high_light both_high_open \
               both_local_high both_local_high_light both_local_high_open \
               local_low local_low_light local_low_open; do
        run_arm edge "$arm"
    done
elif [ "$PART" = "woods" ]; then
    for wood in lakes nobeech; do
        for arm in gales_off gales_local_high gales_local_high_open \
                   gaps_off gaps_local_high gaps_local_high_light gaps_local_high_open; do
            run_arm "$wood" "$arm"
        done
    done
    run_arm lakes gaps_high_open
else
    echo "unknown part: $PART" >&2
    exit 2
fi
