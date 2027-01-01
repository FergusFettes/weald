#!/usr/bin/env bash
# Building, #11: remakes flood_range.yaml. Run from the project root: flood_range.sh ground|bench|boxes|read
# WOLD: a checkout of wold at 3185258. WOLD_STORE, WOLD_LINES: its store gb-a1ade48-coast/natural and rivers britain-recorded-3f8ee24f.npz.
# WOLD_RAW_PATH as wold has it. LIMITS: the figure's 34 rows, private. OUT: a folder for results. SLOT: a command that queues runs, or nothing.
set -eu
: "${OUT:?}"
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
slot=(${SLOT:-nice -n 15})
mkdir -p "$OUT/box"
onwold() { "${slot[@]}" uv run --frozen --with-editable "$WOLD" python "$@"; }
bench() { "${slot[@]}" uv run --frozen python experiments/flood_range.py run "$OUT" "$LIMITS" "$OUT/$1-$2.csv" "$2" "${@:3}"; }
box() { onwold experiments/flood_range_box.py run "$2" "$WOLD_STORE" "$WOLD_LINES" "$OUT/box/$1-$2-$3.jsonl" "$1" sun "${YOUNG:-middle}" "$3" --bog-water on; }
case "${1:?}" in
    ground) for site in Rannoch Carlisle Fylde Wicken Breckland; do onwold experiments/flood_range_ground.py "$WOLD_STORE" "$WOLD_LINES" "$OUT/ground-$site.npz" "$site"; done ;;
    bench)
        for seed in 1 2 3; do
            bench ends-floodplain $seed ends
            bench ends-riverbank $seed ends --place riverbank
            bench kinds-floodplain $seed kinds
            bench nodeaths $seed ends --no-deaths
            bench soil $seed ends --wet-days direct_or_flood
        done ;;
    boxes) for site in Wicken Carlisle; do for seed in 1 2; do box $site 1 $seed; box $site 0.5 $seed; done; box $site 2 1; done ;;
    read)
        for what in ends-floodplain ends-riverbank kinds-floodplain nodeaths soil; do echo "# $what"; uv run --frozen python experiments/flood_range.py read "$OUT/$what"-[123].csv; done
        uv run --frozen python experiments/flood_range_box.py read "$OUT"/box/*.jsonl ;;
    *) exit 2 ;;
esac
