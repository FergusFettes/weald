#!/usr/bin/env bash
set -eu
export NUMBA_NUM_THREADS=16 GUSTS=data/gusts.npz SLOTS=3072
if [[ "$1" == onset_high || "$1" == peat_high ]]; then export SLOTS=6144; fi
echo "2050c52d7a8043ca5041f3753c98b42bdbc4f463605768994dabed1d62bf6b36  $GUSTS" | sha256sum -c -
uv sync --frozen --no-dev
uv run --no-sync --with 'jax[cuda12]==0.12.2' python experiments/highland_map.py "$1"
if [[ "$1" == *trial && "$1" != entry_trial ]]; then
    JAX_PLATFORMS=cpu taskset -c 0-15 uv run --no-sync --with 'jax[cuda12]==0.12.2' python experiments/highland_map.py "${1%trial}cpu"
fi
