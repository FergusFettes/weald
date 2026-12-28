"""Building #29. Paired browsing and beech removal from grown woods."""
import os
import sys
from pathlib import Path
from time import perf_counter

import jax.numpy as jnp
import numpy as np
from kinds import SITES, census, stands
from shared_growth import scales

from weald.processes import browse
from weald.taxa.library import load


def remove(state, kind):
    assert set(state) <= {"n", "h", "slow", "soil", "frac"}
    return state | {k: state[k].at[:, :, :, kind].set(0)
                    for k in ("n", "slow", "h") if k in state}


def fork(r, state, age, seed, params):
    history = r.hist()
    original = r.ground.forcing

    def bitten(years):
        f = original(years)
        assert "est_scale" not in f
        return f | browse.effect(np.full((*f["seed_in"].shape[:-1], 1, r.model.T), .75))

    rows = [census(r, state)]
    try:
        for event in ("quiet", "browse", "remove"):
            r.take_hist(history)
            start = remove(state, r.model.taxa.index("beech")) if event == "remove" else state
            r.ground.forcing = bitten if event == "browse" else original
            end, _, _ = r.run(range(age, age+3), seed=seed, state=start, params=params)
            r.ground.forcing = original
            later, _, _ = r.run(range(age+3, age+30), seed=seed, state=end, params=params)
            rows.extend([census(r, end), census(r, later)])
    finally:
        r.ground.forcing = original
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
        if pilot and count not in (15, 9):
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
                    snapshots.append(fork(r, st, year+100, seed, params))
            runs.append(snapshots)
            times.append(perf_counter()-start)
            print(count, seed, times[-1], flush=True)
            if pilot:
                print(np.array(snapshots).sum(-2).round(2))
        rows.append(runs)
    if not pilot:
        np.savez_compressed(Path(os.getenv("SWARM_JOB_SUMMARY", ".")) / "shocks.npz",
                            names=lib.names, counts=counts, values=rows, times=times)


def contrasts(x):
    quiet = x[:, :, :, 1:3]
    return np.concatenate([x, x[:, :, :, 3:5] - quiet, x[:, :, :, 5:7] - quiet], axis=3)


def score(values):
    # Count, seed, age, reading, climate, kind, measure.
    totals = values.sum(-2)
    area = totals[..., 1:2]
    shares = values[..., 1] / np.where(area > 0, area, 1)
    shares = np.concatenate([shares, area == 0], axis=-1)
    stock = contrasts(totals)
    delta = stock - stock[:1]
    mix = contrasts(shares)
    distance = abs(mix - mix[:1]).sum(-1) / 2
    base = totals[0].mean(0)[:, [0, 1, 2, 3, 4, 5, 6, 1, 2, 1, 2]]
    err = abs(delta).mean(1)
    ratio = np.divide(err, base, out=np.where(err > 0, np.inf, 0.), where=base > 0)
    return np.concatenate([ratio, distance.mean(1)[..., None]], -1), stock, delta, distance


def tell(path):
    with np.load(path) as z:
        counts = z["counts"]
        times = z["times"].reshape(len(counts), -1)
        v = z["values"]
        with np.load(Path(__file__).with_name("growth_drought.npz")) as previous:
            for key in ("names", "counts"):
                np.testing.assert_array_equal(z[key], previous[key])
            np.testing.assert_allclose(v[:, :, :, [0, 2]], previous["values"][:, :, :, [0, 2]],
                                       rtol=1e-10, atol=1e-10)
    errors, stock, delta, distance = score(v)
    print("Empty by reading", (v[..., 0].sum(-1) == 0).sum(axis=(0, 1, 2, 4)))
    print("Patch-years/s", np.rint(9 * 680 / times[:, 1:].mean(1)))
    for j, age in enumerate((100, 500)):
        for label, cols in (("quiet", [0, 1, 2]), ("browse", [3, 4]), ("remove", [5, 6]),
                            ("bite effect", [7, 8]), ("loss effect", [9, 10]),
                            ("all", list(range(11)))):
            worst = errors[:, j][:, cols].max(axis=(1, 2))
            passed = worst <= .10
            print(age, label, [counts[a].min().item() for a in passed.T],
                  counts[passed.all(1)], worst.max(1).round(4))
        for i, count in enumerate(counts):
            for t, label in enumerate(("start", "quiet3", "quiet30", "bite3", "bite30",
                                       "loss3", "loss30", "b3", "b30", "l3", "l30")):
                for k, site in enumerate(SITES):
                    idx = (i, slice(None), j, t, k)
                    print(age, count, label, site, errors[i, j, t, k].round(4),
                          np.column_stack([stock[0, :, j, t, k], delta[idx],
                                           distance[idx]]).round(4))


if __name__ == "__main__":
    if sys.argv[1:] in (["pilot"], ["grow"]):
        grow(sys.argv[1] == "pilot")
    elif len(sys.argv) == 3 and sys.argv[1] == "tell":
        tell(sys.argv[2])
    else:
        sys.exit("pilot | grow | tell shocks.npz")
