# Building. Run from the root with the Breckland inputs of #37 and Rannoch gusts.
set -euo pipefail
export NUMBA_NUM_THREADS=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export M=3 REP=individuals GPLACE=9 GUSTS=data/gusts.npz BENCH_WEATHER=out/bench.npz
uv sync --frozen
uv run --no-sync --with ./data/wold-7ce75db python experiments/storm_pulse.py data/breck37 "$BENCH_WEATHER"
gpu(){ uv run --no-sync --with 'jax[cuda12]==0.12.2' python "$@"; }
gpu -c 'import jax; print(jax.devices()); assert jax.devices()[0].platform=="gpu"'
export JAX_COMPILATION_CACHE_DIR="$PWD/out/jit"
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0.5
# Keep each paired comparison on one device. The old residual variance floor
# was 1e-6 (98dc1b8). Reproduce that split just inside the present guard.
run_stand(){
    local kind=$1 seed=$2
    export N=$3 RULE=$4 SPREAD=$5
    local dest="$SWARM_JOB_SUMMARY/$kind-$seed-$N-$RULE-$SPREAD.json"
    local args=(bench_box/stands_cell.py "$kind" "$seed")
    if [[ $N == 9 && $kind == oak && $seed == 1 ]]; then
        gpu "${args[@]}" > "$dest"
    else
        CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu .venv/bin/python -c '
import os, sys
available = sorted(os.sched_getaffinity(0))
start = 2 * int(os.environ["SLOT"])
os.sched_setaffinity(0, [available[i % len(available)] for i in (start, start + 1)])
os.execv(sys.executable, [sys.executable, *sys.argv[1:]])' "${args[@]}" > "$dest"
    fi
}
export -f run_stand gpu
for n in 9 4 1; do
    for kind in oak pine; do
        for seed in 1 2 3; do
            for spread in 0 .15 .18 .24999799999199993; do
                echo "$kind $seed $n gales_pulse $spread"
                if [[ $kind == oak ]]; then echo "$kind $seed $n gales_pulse_winter $spread"; fi
            done
            echo "$kind $seed $n gales .15"
            if [[ $kind == oak ]]; then echo "$kind $seed $n gales_winter .15"; fi
        done
    done
done > out/arms
grep '^oak 1 9 ' out/arms | xargs -n5 -P1 bash -ec 'run_stand "$@"' _ &
device=$!
grep -v '^oak 1 9 ' out/arms | xargs -n5 -P10 --process-slot-var=SLOT bash -ec 'run_stand "$@"' _
wait "$device"
