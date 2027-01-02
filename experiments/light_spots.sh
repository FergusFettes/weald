#!/bin/bash
# Building #9. LIGHTS names the light arms (light_spots.yaml: the first run had the four, the second LIGHTS="even_many s05_many").
# 108 woods on CPU, 16 at a time, 2 threads each. Files go to the job's summary folder.
set -eu
uv sync --frozen
export NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=2 JAX_PLATFORMS=cpu XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2"
export OAK_OUT="$SWARM_JOB_SUMMARY" YEARS="${1:-600}"
for seed in 1 2 3; do for wood in lakes nobeech lowland; do for storm in ${STORMS:-gales edge gaps}; do for light in ${LIGHTS:-even s02 s05 s05_moving}; do
    echo "$wood ${storm}_$light $seed"
done; done; done; done | xargs -P 16 -L 1 bash -c 'uv run --no-sync python experiments/light_spots.py run "$0" "$1" "$2" "$YEARS" 2>&1 | grep -v "^weald settings"'
uv run --no-sync python experiments/light_spots.py table "$OAK_OUT" > "$OAK_OUT/light_spots.csv"
