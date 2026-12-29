"""Building, #4. Run from the repo root with uv run python experiments/mar_water.py."""
import itertools
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

import numpy as np

# Pearson et al. (2011), section 3.1.1. Constant depths are scenarios for Derry.
ARMS = [("lui",), ("derry",), ("derry", "0.07"), ("derry", "0.35"), ("derry", "0.43")]
SEEDS = (1, 2, 3)


def run(case):
    (glen, *depth), end, seed = case
    cpu = cores.get()
    try:
        cmd = ["taskset", "-c", str(cpu), sys.executable, "bench_box/mar_lodge.py", glen, end, str(seed), *depth]
        output = subprocess.check_output(cmd, text=True, env=env)
        return output.splitlines()[-1]
    finally:
        cores.put(cpu)


if __name__ == "__main__":
    dest = Path(os.environ.get("SWARM_JOB_SUMMARY", "."))
    gusts = dest / "calm.npz"
    # Prior for a calm control. The reference gust is immaterial at zero gust.
    np.savez(gusts, g50_9=30., **{f"gust_9_{i}": np.zeros(30) for i in SEEDS})
    env = dict(os.environ, SIDE="32", SLOTS="160", GUSTS=str(gusts), SEND="hill",
               JAX_COMPILATION_CACHE_DIR=str((dest.parent / "jax-cache").resolve()),
               JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="0.1")
    env.pop("BITES", None)
    cores = Queue()
    for core in sorted(os.sched_getaffinity(0))[:10]:
        cores.put(core)
    cases = itertools.product(ARMS, ("low", "high"), SEEDS)
    with ThreadPoolExecutor(cores.qsize()) as pool, (dest / "mar.jsonl").open("w") as out:
        for line in pool.map(run, cases):
            print(line, file=out, flush=True)
