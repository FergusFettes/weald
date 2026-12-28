"""Building, #29. uv run python experiments/kinds.py pilot | grow | tell kinds.npz"""
import csv
import os
import sys
from itertools import combinations
from pathlib import Path
from time import perf_counter

import jax.numpy as jnp
import numpy as np

from weald.bench.common import runner
from weald.ground.contract import DEFAULT_CLASSES, Grid
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.taxa.library import load

# Milder dry and cold probes than bench.common so trees can reach 7 cm.
PROBES = {"mesic": dict(t_mean=9., precip=850.), "dry": dict(t_mean=11., precip=500.), "cold": dict(t_mean=5.5, precip=900.)}
SITES = ("mesic", "dry", "cold")
SEEDS = (1, 2, 3)


def mixes(n):
    # All singles and pairs. Rotate a shuffled order to balance inclusion at each size.
    rng = np.random.default_rng(29)
    rows = [np.eye(n, dtype=bool)]
    rows.append(rows[0][list(combinations(range(n), 2))].any(1))
    for k in range(3, n):
        while True:
            order = rng.permutation(n)
            block = np.array([np.roll(order, i) < k for i in range(n)])
            if len(np.unique(block, axis=0)) == n:
                break
        rows.append(block)
    return np.vstack([*rows, np.ones(n, bool)])


def stands(lib, masks, patches, *, compact=True):
    n = len(lib.names)
    m = len(masks)
    moist = next(c for c in DEFAULT_CLASSES if c.name == "moist")
    climate = {key: np.array([PROBES[s][key] for s in SITES]).repeat(m)[:, None]
               for key in ("t_mean", "precip")}
    g = SyntheticGround(Grid(m * len(SITES), patches, 30.), classes=(moist,),
                        t_amp=6., soil_depth=1., **climate)
    rain = np.tile(n * rates.SEED_HALF * masks / masks.sum(1, keepdims=True), (len(SITES), 1))
    original = g.forcing

    def forcing(years):
        shape = (len(years), *g.grid.shape, n)
        return original(years) | {"seed_in": np.broadcast_to(rain[None, :, None], shape)}

    g.forcing = forcing
    r = runner("bins", g, lib=lib, dispersal="none", seed_rain=0., disturbance="none",
               establishment="forclim1994_seeded", number="whole", n_bins=40, compact=compact)
    # Same patch draws in every row, including the dry and cold repeats.
    assert r.gcell.shape == g.grid.shape
    r.gcell = jnp.broadcast_to(r.gcell[:1], r.gcell.shape)
    return r


def census(r, st):
    patches = r.grid.shape[1]
    h, count, q, _ = r.model._elements(st, r.model.live(r.params))
    d = np.asarray(rates.stem_dbh(h, q))
    stems = np.asarray(count) * (d >= 7)
    area = stems * np.pi * (d / 200)**2
    data = np.stack([x.sum((1, 2, 4)) for x in (stems, area)], -1)
    data /= patches * 30**2 / 1e4
    assert np.isfinite(data).all()
    return data


def grow(pilot):
    lib = load("british15")
    n = len(lib.names)
    masks = mixes(n)
    if pilot:
        masks = masks[[0, 1, n, -1]]
    patches = 1 if pilot else 3
    m = len(masks)
    r = stands(lib, masks, patches)
    times = []
    rows = []
    for seed in SEEDS[:1] if pilot else SEEDS:
        st = r.init_state()
        for start in range(0, 100 if pilot else 500, 100):
            t = perf_counter()
            st, _, _ = r.run(range(start, start + 100), seed=seed, state=st)
            data = census(r, st)
            assert not data[np.tile(~masks, (len(SITES), 1))].any()
            rows.append(data.reshape(len(SITES), m, n, 2))
            times.append(perf_counter() - t)
            print(seed, start+100, times[-1], rows[-1].sum(-2) if pilot else "", flush=True)
    if not pilot:
        np.savez_compressed(Path(os.getenv("SWARM_JOB_SUMMARY", ".")) / "kinds.npz",
                            names=lib.names, masks=masks, times=times,
                            values=np.array(rows).reshape(len(SEEDS), 5, len(SITES), m, n, 2))


def tell(path):
    """CSV by seed. Best single selected separately per measure over all three seeds."""
    with np.load(path) as z:
        names, masks, values = z["names"], z["masks"], z["values"]
        print("warm stand-years/s", 100 * 3 * len(SITES) * len(masks) / z["times"][1:].mean(),
              file=sys.stderr)
    n = len(names)
    np.testing.assert_array_equal(masks, mixes(n))
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["site", "year", "measure", "k", "mixes", "seed", "mean", "minus_single_mean",
                  "best_single", "minus_best", "above_best", *names])
    for i, site in enumerate(SITES):
        for j, year in enumerate(range(100, 501, 100)):
            for a, measure in enumerate(("stems", "area")):
                by_kind = values[:, j, i, :, :, a]
                totals = by_kind.sum(-1)
                singles = totals[:, :n]
                best = singles.mean(0).argmax()
                for k in range(1, n + 1):
                    keep = masks.sum(1) == k
                    assert np.ptp(masks[keep].sum(0)) == 0
                    for b, seed in enumerate(SEEDS):
                        mean = totals[b, keep].mean()
                        single = singles[b, best]
                        shares = by_kind[b, keep].mean(0) / mean if mean else [None] * n
                        out.writerow([site, year, measure, k, keep.sum(), seed, round(mean, 3),
                                      round(mean - singles[b].mean(), 3), names[best],
                                      round(mean - single, 3), (totals[b, keep] > single).sum(),
                                      *[round(x, 5) if x is not None else "" for x in shares]])


if __name__ == "__main__":
    if sys.argv[1:] in (["pilot"], ["grow"]):
        grow(sys.argv[1] == "pilot")
    elif len(sys.argv) == 3 and sys.argv[1] == "tell":
        tell(sys.argv[2])
    else:
        sys.exit(__doc__)
