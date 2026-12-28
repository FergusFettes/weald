"""Building #29. Learn groups on old shocks and score on fresh seeds."""
import os
import sys
from itertools import combinations
from pathlib import Path
from time import perf_counter

import jax.numpy as jnp
import numpy as np
from growth_shocks import fork, score
from kinds import stands
from shared_growth import scales

from weald.taxa.library import load


def features(v):
    # Seed, reading, climate, kind, measure.
    quiet = v[:, 1:3]
    base = quiet.sum(-2).mean(0)
    assert (base > 0).all()
    effects = [(v[:, i:i+2] - quiet).mean(0) / base[..., None, :] for i in (3, 5)]
    return np.moveaxis(np.array(effects), -2, 0).reshape(v.shape[-2], -1)


def response_rates(x, f):
    groups = [[i] for i in range(len(x))]
    while len(groups) > 1:
        centres = [f[g].mean(0) for g in groups]

        def cost(pair, centres=centres):
            i, j = pair
            return ((centres[i] - centres[j])**2).sum() / (
                1/len(groups[i]) + 1/len(groups[j]))

        i, j = min(combinations(range(len(groups)), 2), key=cost)
        groups[i].extend(groups.pop(j))
        y = x.copy()
        for g in groups:
            y[g] = x[g].mean()
        yield y


def grow(pilot):
    lib = load("british15")
    r = stands(lib, np.ones((1, 15), bool), 3)
    assert r.cfg.growth_state == "diameter" and r.cfg.height_growth == "kg"
    with np.load(Path(__file__).with_name("growth_shocks.npz")) as z:
        np.testing.assert_array_equal(lib.names, z["names"])
        assert z["counts"][0] == 15
        f = features(z["values"][0, :, 0])
    x = np.asarray(r.params["kg_g1"])
    arms = list(scales(x)) + list(response_rates(x, f))
    assert [len(np.unique(a)) for a in arms] == [15, *range(14, 0, -1), *range(14, 0, -1)]
    rows, times = [], []
    for i, y in enumerate(arms):
        if pilot and i not in (0, 4, 18):
            continue
        p = r.params | {"kg_g1": jnp.asarray(y)}
        np.testing.assert_array_equal(r.model._slope(r.model.live(p), 1.)[1], y)
        runs = []
        for seed in ([7] if pilot else [7, 8, 9]):
            start = perf_counter()
            r.take_hist({})
            st, _, _ = r.run(range(100), seed=seed, state=r.init_state(), params=p)
            runs.append(fork(r, st, 100, seed, p))
            times.append(perf_counter()-start)
            print(i, seed, times[-1], flush=True)
        rows.append(runs)
        if pilot:
            print(np.array(runs).sum(-2).round(2))
    assert np.isfinite(rows).all()
    if not pilot:
        np.savez_compressed(Path(os.getenv("SWARM_JOB_SUMMARY", ".")) / "response.npz",
                            names=lib.names, rates=arms, values=rows, times=times)


def tell(path):
    with np.load(path) as z:
        v = z["values"]
        times = z["times"].reshape(len(v), 3)
        rates = z["rates"]
        names = z["names"]
    np.testing.assert_allclose(v[14], v[-1], atol=1e-10, rtol=1e-10)
    err, stock, delta, distance = score(v[:, :, None])
    for label, start in (("trait", 1), ("response", 15)):
        ids = [0, *range(start, start+14)]
        counts = np.arange(15, 0, -1)
        print(label, "patch-years/s", np.rint(9*190/times[ids, 1:].mean(1)))
        for event, cols in (("quiet", [0, 1, 2]), ("browse", [3, 4, 7, 8]),
                            ("remove", [5, 6, 9, 10]), ("all", list(range(11)))):
            worst = err[ids, 0][:, cols].max((1, 2))
            print(event, counts[worst.max(1) <= .10], worst.round(4).tolist())
        for count, i in zip(counts, ids):
            e = err[i, 0]
            t, s, m = np.unravel_index(e.argmax(), e.shape)
            idx = (i, slice(None), 0, t, s)
            print(label, count, t, s, m, e.max().round(5),
                  np.column_stack([stock[0, :, 0, t, s], delta[idx], distance[idx]]).round(4))
            print([names[rates[i] == a].tolist() for a in np.unique(rates[i])
                   if (rates[i] == a).sum() > 1])


if __name__ == "__main__":
    if sys.argv[1:] in (["pilot"], ["grow"]):
        grow(sys.argv[1] == "pilot")
    elif len(sys.argv) == 3 and sys.argv[1] == "tell":
        tell(sys.argv[2])
    else:
        sys.exit("pilot | grow | tell response.npz")
