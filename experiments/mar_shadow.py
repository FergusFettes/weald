"""Building #3. Run from root with uv run python experiments/mar_shadow.py."""
import itertools
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

import numpy as np

ARMS = list(itertools.product((64, 32, 16), (1, 4)))
SEEDS = (1, 2, 3)


def run(case):
    (shadow, mean), end, seed = case
    cpu = cores.get()
    try:
        cmd = ["taskset", "-c", str(cpu), sys.executable, "bench_box/mar_lodge.py", "lui", end, str(seed)]
        output = subprocess.check_output(cmd, text=True, env=dict(env, BED="quarter", SHADOW_M=str(shadow), MEAN=str(mean)))
        return output.splitlines()[-1]
    finally:
        cores.put(cpu)


if __name__ == "__main__":
    dest = Path(os.environ.get("SWARM_JOB_SUMMARY") or tempfile.mkdtemp())
    gusts = dest / "calm.npz"
    # Prior for a calm control. The reference gust is immaterial at zero gust.
    np.savez(gusts, g50_9=30., **{f"gust_9_{i}": np.zeros(30) for i in SEEDS})
    env = dict(os.environ, SIDE="24", SLOTS="256", GUSTS=str(gusts), SEND="hill",
               JAX_COMPILATION_CACHE_DIR=str((dest.parent / "jax-cache").resolve()),
               JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="0.1")
    env.pop("BITES", None)
    cores = Queue()
    for core in sorted(os.sched_getaffinity(0))[:18]:
        cores.put(core)
    cases = itertools.product(ARMS, ("low", "high"), SEEDS)
    with ThreadPoolExecutor(cores.qsize()) as pool, (dest / "shadow.jsonl").open("w") as out:
        for line in pool.map(run, cases):
            print(line, file=out, flush=True)
