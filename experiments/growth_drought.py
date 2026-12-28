"""Building #29. Fresh seeds and drought forks from shared_growth."""
import os
import sys
from pathlib import Path
from time import perf_counter

import jax.numpy as jnp
import numpy as np
from kinds import SITES, census, stands
from shared_growth import scales

from weald.taxa.library import load


def fork(r, state, age, seed, params):
    history = r.hist()
    rain = r.ground.precip
    rows = []
    try:
        for factor in (1., .25):
            r.take_hist(history)
            r.ground.precip = rain * factor
            end, _, _ = r.run(range(age, age+2), seed=seed, state=state, params=params)
            r.ground.precip = rain
            later, _, _ = r.run(range(age+2, age+30), seed=seed, state=end, params=params)
            rows.append([census(r, end), census(r, later)])
    finally:
        r.ground.precip = rain
        r.take_hist(history)
    return rows


def grow(pilot):
    lib = load("british15")
    r = stands(lib, np.ones((1, len(lib.names)), bool), 3)
    assert r.cfg.growth_state == "diameter" and r.cfg.height_growth == "kg"
    arms = list(scales(np.asarray(r.params["kg_g1"])))
    counts = [len(np.unique(y)) for y in arms]
    assert counts == list(range(15, 0, -1))
    rows, times = [], []
    for count, y in zip(counts, arms):
        if pilot and count not in (15, 6):
            continue
        params = r.params | {"kg_g1": jnp.asarray(y)}
        runs = []
        for seed in ([4] if pilot else [4, 5, 6]):
            start = perf_counter()
            r.take_hist({})
            st = r.init_state()
            snapshots = []
            for year in range(0, 100 if pilot else 500, 100):
                st, _, _ = r.run(range(year, year+100), seed=seed, state=st, params=params)
                if year in (0, 400):
                    quiet, dry = fork(r, st, year+100, seed, params)
                    snapshots.append([census(r, st), *quiet, *dry])
            runs.append(snapshots)
            times.append(perf_counter()-start)
            print(count, seed, times[-1], flush=True)
            if pilot:
                print(np.array(snapshots).sum(-2).round(2))
        rows.append(runs)
    if not pilot:
        np.savez_compressed(Path(os.getenv("SWARM_JOB_SUMMARY", ".")) / "drought.npz",
                            names=lib.names, counts=counts, values=rows, times=times)


if __name__ == "__main__":
    if sys.argv[1:] in (["pilot"], ["grow"]):
        grow(sys.argv[1] == "pilot")
