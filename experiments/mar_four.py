"""Building #3. Run from the repository root with SWARM_JOB_SUMMARY set."""
import itertools
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


def run(item):
    side, count, shadow, end, seed = item
    env = dict(base, SIDE=str(side), SHADOW_M=str(shadow))
    if count:
        env.update(COUNT=count, DEATH="0.1")
    cmd = [sys.executable, "bench_box/mar_lodge.py", "lui", end, str(seed)]
    return subprocess.check_output(cmd, text=True, env=env).splitlines()[-1]


def batch(cpu_cases):
    cpu, cases = cpu_cases
    os.sched_setaffinity(0, {cpu})
    return [run(case) for case in cases]


if __name__ == "__main__":
    dest = Path(os.environ["SWARM_JOB_SUMMARY"])
    gusts = dest / "calm.npz"
    seeds = (1, 2, 3)
    np.savez(gusts, g50_9=30., **{f"gust_9_{i}": np.zeros(30) for i in seeds})
    base = dict(os.environ, SLOTS="160", GUSTS=str(gusts), SEND="hill", BED="quarter", MEAN="1", ENTRY_FROM="1985",
                JAX_COMPILATION_CACHE_DIR=str((dest.parent / "jax-cache").resolve()),
                JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="0.1")
    for key in ("BITES", "COUNT", "DEATH"):
        base.pop(key, None)
    cases = list(itertools.product([40], ["pine_four"], [16, 64], ["high"], seeds))
    cases.extend(itertools.product([24], [None, "pine_four", "standing"], [16, 64], ["high", "low"], seeds))
    cpus = sorted(os.sched_getaffinity(0))[:int(os.environ.get("WORKERS", 21))]
    with ThreadPoolExecutor(len(cpus)) as pool, (dest / "four.jsonl").open("w") as out:
        for rows in pool.map(batch, [(cpu, cases[i::len(cpus)]) for i, cpu in enumerate(cpus)]):
            print(*rows, sep="\n", file=out, flush=True)
