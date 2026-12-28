"""Building #29. Share diameter growth scales in the full mix of kinds.py."""
import os
import sys
from itertools import combinations
from pathlib import Path
from time import perf_counter

import jax.numpy as jnp
import numpy as np
from kinds import SEEDS, SITES, census, stands

from weald.taxa.library import load


def scales(x):
    """Ward merges, smallest increase in squared error first."""
    groups = [[i] for i in range(len(x))]
    while True:
        y = x.copy()
        for g in groups:
            y[g] = x[g].mean()
        yield y
        if len(groups) == 1:
            break

        def cost(pair, y=y):
            a, b = pair
            return (y[a[0]] - y[b[0]])**2 / (1/len(a) + 1/len(b))

        a, b = min(combinations(groups, 2), key=cost)
        a.extend(b)
        groups.remove(b)


def grow(pilot):
    lib = load("british15")
    r = stands(lib, np.ones((1, len(lib.names)), bool), 3)
    assert r.cfg.growth_state == "diameter" and r.cfg.height_growth == "kg"
    x = np.asarray(r.params["kg_g1"])
    arms = list(scales(x))
    if pilot:
        arms = arms[::len(x)-1]
    rows, times = [], []
    for y in arms:
        p = r.params | {"kg_g1": jnp.asarray(y)}
        np.testing.assert_array_equal(r.model._slope(r.model.live(p), 1.)[1], y)
        runs = []
        for seed in SEEDS[:1] if pilot else SEEDS:
            st = r.init_state()
            snapshots = []
            for start in range(0, 100 if pilot else 500, 100):
                t = perf_counter()
                st, _, _ = r.run(range(start, start+100), seed=seed, state=st, params=p)
                snapshots.append(census(r, st))
                times.append(perf_counter()-t)
            runs.append(snapshots)
        rows.append(runs)
        print(len(np.unique(y)), snapshots[-1].sum(1), times[-1], flush=True)
    if not pilot:
        np.savez_compressed(Path(os.getenv("SWARM_JOB_SUMMARY", ".")) / "growth.npz",
                            names=lib.names, scales=arms, values=rows, times=times)


def tell(path):
    """Axes are group count (descending), seed, century, climate, kind, measure."""
    with np.load(path) as z:
        v = z["values"][:, :, [0, -1]]
        times = z["times"].reshape(len(v), -1)
        names, arms = z["names"], z["scales"]
    totals = v.sum(-2)
    delta = totals - totals[:1]
    assert (totals > 0).all()
    shares = v / totals[..., None, :]
    tv = abs(shares - shares[:1]).sum(-2) / 2
    error = abs(delta).mean(1) / totals[0].mean(0)
    scores = np.concatenate([error, tv.mean(1)[..., 1:]], axis=-1)
    print("groups, warm patch-years/s, worst stems, area, trunk TV at 100 then 500")
    for i, score in enumerate(scores):
        # Omit first block of each arm for equal timing windows.
        print(len(v)-i, round(900/times[i, 1:].mean()), score.max(1).round(4).flatten())
    for i in range(len(v)):
        print(len(v)-i, "paired changes by year and site, seeds in rows")
        for j, year in enumerate((100, 500)):
            for k, site in enumerate(SITES):
                print(year, site, np.column_stack((totals[0, :, j, k], delta[i, :, j, k],
                                                   tv[i, :, j, k, 1])).round(4))
        print(dict(zip(names.tolist(), arms[i].round(2).tolist())))
    print("Full vs next seed, mean absolute relative errors and trunk TV")
    print((abs(totals[0]-np.roll(totals[0], 1, axis=0)).mean(0)/totals[0].mean(0)).round(4))
    print((abs(shares[0]-np.roll(shares[0], 1, axis=0)).sum(-2).mean(0)/2)[..., 1].round(4))


if __name__ == "__main__":
    if sys.argv[1:] in (["pilot"], ["grow"]):
        grow(sys.argv[1] == "pilot")
    elif len(sys.argv) == 3 and sys.argv[1] == "tell":
        tell(sys.argv[2])
    else:
        sys.exit("pilot | grow | tell growth.npz")
