#!/usr/bin/env bash
# oak2 cell runs on the box: 3 arms x gusts +10/+15 x 3 seeds, 5 at a time, 2 threads each.
cd /work/weald-yew && mkdir -p out
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2" OMP_NUM_THREADS=2
both='{"yew_measured": true, "oak_measured": true}'
for shift in 10 15; do for seed in 0 1 2; do for c in both both_nobeech lib_nobeech; do
  cfg=$both; [[ $c == lib_nobeech ]] && cfg='{}'; drop=""; [[ $c == *nobeech ]] && drop=beech
  printf '%s\t%s\t%s\t%s\t%s\n' "$c" "$cfg" "$shift" "$seed" "$drop"
done; done; done | { while IFS=$'\t' read -r c cfg shift seed drop; do
  while (( $(jobs -r | wc -l) >= 5 )); do sleep 2; done
  ( WEALD_DROP=$drop uv run --no-sync python -I bench_box/cell.py 1 "$cfg" $shift $seed out/${c}_w${shift}_seed$seed.npz > out/${c}_w${shift}_seed$seed.log 2>&1; echo "$c $shift $seed exit $?" ) &
done; wait; }
