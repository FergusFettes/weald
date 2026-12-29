"""Building #3. Run from root with uv run python experiments/mar_standing.py. Every arm in one batch, three seeds."""
import itertools
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

import numpy as np

COUNTS = ({}, {"COUNT": "extra"}, *({"COUNT": "standing", "DEATH": d} for d in ("0.05", "0.1", "0.15", "0.19")))
SHADOWS = ("64", "16", "12")  # today's; the last bench's; inside the 10-15 m the Causse Mejean account gives
SEEDS = (1, 2, 3)


def run(case):
    count, shadow, start, end, seed = case
    cpu = cores.get()
    try:
        cmd = ["taskset", "-c", str(cpu), sys.executable, "bench_box/mar_lodge.py", "lui", end, str(seed)]
        return subprocess.check_output(cmd, text=True, env=dict(env, BED="quarter", SHADOW_M=shadow, ENTRY_FROM=start, MEAN="1", **count)).splitlines()[-1]
    finally:
        cores.put(cpu)


if __name__ == "__main__":
    dest = Path(os.environ["SWARM_JOB_SUMMARY"])
    gusts = dest / "calm.npz"
    np.savez(gusts, g50_9=30., **{f"gust_9_{i}": np.zeros(30) for i in SEEDS})  # calm control, as mar_shadow
    env = dict(os.environ, SIDE="24", SLOTS="160", GUSTS=str(gusts), SEND="hill",
               JAX_COMPILATION_CACHE_DIR=str((dest.parent / "jax-cache").resolve()),
               JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="0.1")
    for k in ("BITES", "COUNT", "DEATH"):
        env.pop(k, None)
    cores = Queue()
    for core in sorted(os.sched_getaffinity(0))[:int(os.environ.get("WORKERS", 18))]:
        cores.put(core)
    cases = list(itertools.product(COUNTS, SHADOWS, ("1985", "2005"), ("low", "high"), SEEDS))
    with ThreadPoolExecutor(cores.qsize()) as pool, (dest / "standing.jsonl").open("w") as out:
        for line in pool.map(run, cases):
            print(line, file=out, flush=True)
