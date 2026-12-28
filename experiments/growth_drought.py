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


def contrasts(x):
    """Append the drought effect at +2 and +30 to the five stock readings."""
    return np.concatenate([x, x[:, :, :, 3:5] - x[:, :, :, 1:3]], axis=3)


def scores(v):
    # Rate count, seed, start age, census, site, kind, stems or area.
    totals = v.sum(-2)
    assert (totals > 0).all()
    shares = v[..., 1] / totals[..., 1, None]
    stocks = contrasts(totals)
    change = stocks - stocks[:1]
    base = totals[0].mean(0)[:, [0, 1, 2, 3, 4, 1, 2]]
    composition = contrasts(shares)
    distance = abs(composition - composition[:1]).sum(-1) / 2
    errors = np.concatenate([abs(change).mean(1) / base, distance.mean(1)[..., None]], -1)
    return errors, stocks, change, distance


def tell(path):
    with np.load(path) as z:
        counts = z["counts"]
        seconds = z["times"].reshape(len(counts), -1)
        errors, stocks, change, distance = scores(z["values"])
    # Each run grows nine patches for 500 years plus four 30-year branches.
    speed = 9 * 620 / seconds[:, 1:].mean(1)
    worst = errors.max(axis=(-1, -2))
    for i, count in enumerate(counts):
        print(count, round(speed[i]), worst[i].round(4).flatten())
    for j, age in enumerate((100, 500)):
        for label, cols in (("start", [0]), ("quiet", [0, 1, 2]), ("dry", [3, 4]),
                            ("effect", [5, 6]), ("all", list(range(7)))):
            passed = errors[:, j][:, cols].max(axis=(1, 2)) <= .1
            print(age, label, "minima", [counts[a].min().item() for a in passed.T],
                  "joint", counts[passed.all(1)])
        for i, count in enumerate(counts):
            for t, label in enumerate(("start", "quiet2", "quiet30", "dry2", "dry30",
                                       "effect2", "effect30")):
                for k, site in enumerate(SITES):
                    idx = (i, slice(None), j, t, k)
                    print(age, count, label, site, errors[i, j, t, k].round(4),
                          np.column_stack([stocks[0, :, j, t, k], change[idx],
                                           distance[idx]]).round(4))


if __name__ == "__main__":
    if sys.argv[1:] in (["pilot"], ["grow"]):
        grow(sys.argv[1] == "pilot")
    elif len(sys.argv) == 3 and sys.argv[1] == "tell":
        tell(sys.argv[2])
    else:
        sys.exit("pilot | grow | tell drought.npz")
