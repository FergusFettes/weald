#!/usr/bin/env bash
# Building, #2. Run from the project root on 24 CPUs.
set -eu
arms=(whole+bog+birchpaired{,+winter,+shared,+winter+shared})
case "$1" in
    early) READ=400; arms+=(whole whole+quickbirch whole+bog whole+bog+quickbirch) ;;
    late) READ=400,1000 ;;
    *) exit 2 ;;
esac
export NUMBA_NUM_THREADS=2 READ SLOTS=3072 GUSTS=data/gusts.npz
echo "2050c52d7a8043ca5041f3753c98b42bdbc4f463605768994dabed1d62bf6b36  $GUSTS" | sha256sum -c -
uv sync --frozen --no-dev
mkdir "$1"
export out="$1"
for seed in 1 2 3; do
    for arm in "${arms[@]}"; do
        for count in low high; do
            echo "$arm" "$count" "$seed"
        done
    done
done | xargs -P12 -n3 --process-slot-var=slot bash -ec '
    taskset -c "$((2*slot)),$((2*slot+1))" .venv/bin/python experiments/highland_balance.py "$@" > "$out/$1-$2-$3.jsonl"
' _
cat "$out"/*.jsonl > "$out.jsonl"
