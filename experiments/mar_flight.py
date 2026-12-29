"""Building #3. Run from the repository root with SWARM_JOB_SUMMARY set."""
import itertools
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


def run(item):
    mean, local, end, seed = item
    env = dict(base, MEAN=str(mean))
    if local:
        env["PINE_LOCAL"] = f"12,{local}"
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
    base = dict(os.environ, SLOTS="160", GUSTS=str(gusts), SEND="hill", BED="quarter", SIDE="24", COUNT="pine_four", DEATH="0.1", ENTRY_FROM="1985",
                JAX_COMPILATION_CACHE_DIR=str((dest.parent / "jax-cache").resolve()),
                JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="0.1")
    for key in ("BITES", "PINE_LOCAL", "SHADOW_M"):
        base.pop(key, None)
    cases = list(itertools.product([1, 4], [0, .8, .9, 1], ["high", "low"], seeds))
    cpus = sorted(os.sched_getaffinity(0))[:int(os.environ.get("WORKERS", 16))]
    with ThreadPoolExecutor(len(cpus)) as pool, (dest / "flight.jsonl").open("w") as out:
        for rows in pool.map(batch, [(cpu, cases[i::len(cpus)]) for i, cpu in enumerate(cpus)]):
            print(*rows, sep="\n", file=out, flush=True)
