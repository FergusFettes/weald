"""Building #29. Lose parent identity after the annual crop is counted."""
import os
import sys
from pathlib import Path
from time import perf_counter

import jax.numpy as jnp
import numpy as np
from growth_shocks import fork, score
from kinds import census, stands

from weald.core.spatial import kernels
from weald.taxa.library import load


def ring(k, n):
    # Fold both axes of a periodic 1 x n strip. Kind, source, destination.
    offset = np.arange(k.shape[-1]) - k.shape[-1] // 2
    dest = (np.arange(n)[:, None] + offset) % n
    return np.einsum("tx,ixj->tij", k.sum(1), np.eye(n)[dest])


def pool(labels, paths):
    same = labels[:, None] == labels
    split = same / same.sum(1, keepdims=True)
    return dict(split=jnp.asarray(split), paths=jnp.asarray(
        np.einsum("ab,bij->aij", split, paths)))


def land(crop, p):
    # Equal split before travel is equivalent to splitting the group at landing.
    return jnp.einsum("...ict,tij->...jct", crop @ p["split"], p["paths"])


def connect(r):
    # Local seed_density still divides by cell area. Move counts first.
    assert r.cfg.dispersal == "none" and r.cfg.patch_m2 is None
    assert len(r.model.classes) == 1 and r.cfg.seed_rain == 0
    original = r.model.phase_a

    def travel(state, f, p, *args, **kw):
        st, crop, *rest = original(state, f, p, *args, **kw)
        return st, land(crop, p), *rest

    r.model.phase_a = travel
    forcing = r.ground.forcing

    def outside(years):
        f = forcing(years)
        f["seed_in"] = f["seed_in"] * (np.asarray(years) < 100)[:, None, None, None]
        return f

    r.ground.forcing = outside


def grow(pilot, *, joint=False, drought=None, meter=None):
    lib = load("british15")
    r = stands(lib, np.ones((1, 15), bool), 3, compact=False)
    connect(r)
    k, _ = kernels("two_dt", r.params["disp_m"], 30., 150.)
    paths = ring(k, 3)
    with np.load(Path(__file__).with_name("response.npz")) as z:
        np.testing.assert_array_equal(z["names"], lib.names)
        labels = z["rates"]
    np.testing.assert_array_equal(labels[0], r.params["kg_g1"])
    params = [r.params | pool(a, paths) for a in labels]
    if joint:
        # The runner traces edits using the keys in its own parameter dictionary.
        r.params.update(pool(labels[0], paths))
        for p, rates in zip(params, labels):
            p["kg_g1"] = jnp.asarray(rates)
            np.testing.assert_array_equal(r.model._slope(r.model.live(p), 1.)[1], rates)
    seeds = [13, 14, 15] if joint else [10, 11, 12]
    filename = "joint.npz" if joint else "pools.npz"
    if drought:
        assert joint
        seeds = [22] if pilot else list(range(16, 22))
        filename = "joint_drought.npz"
    if meter:
        assert drought
        meter(r)
        seeds = [29] if pilot else list(range(23, 29))
        filename = "joint_gain.npz"
    rows, times, gains = [], [], []
    for seed in (seeds[:1] if pilot else seeds):
        r.take_hist({})
        state, _, _ = r.run(range(100), seed=seed, state=r.init_state(), params=params[0])
        history = r.hist()
        runs, seconds, increments = [], [], []
        order = np.arange(len(params))
        if meter:
            np.random.default_rng(seed).shuffle(order)
        for i in order:
            p = params[i]
            if pilot and i not in (0, 4, 14):
                continue
            if meter:
                r.gains.clear()
            start = perf_counter()
            runs.append(fork(r, state, 100, seed, p))
            later, _, _ = r.run(range(100, 300), seed=seed, state=state, params=p)
            runs[-1].append(census(r, later))
            r.take_hist(history)
            if drought:
                dry = drought(r, state, seed, p)
                if pilot:
                    print("dry minus quiet", (np.array(dry) - runs[-1][1:3]).sum(-2))
                runs[-1].extend(dry)
            if meter:
                increments.append(np.stack(r.gains))
                if pilot:
                    print("gain", i, increments[-1].sum(-1))
            seconds.append(perf_counter()-start)
            print(seed, i, seconds[-1], runs[-1][7].sum(1).round(2), flush=True)
        if meter and not pilot:
            undo = np.argsort(order)
            runs, seconds = np.array(runs)[undo], np.array(seconds)[undo]
            gains.append(np.array(increments)[undo])
        rows.append(runs)
        times.append(seconds)
    assert np.isfinite(rows).all()
    if not pilot:
        np.savez_compressed(Path(os.getenv("SWARM_JOB_SUMMARY", ".")) / filename,
                            names=lib.names, labels=labels, values=np.swapaxes(rows, 0, 1),
                            times=np.array(times).T,
                            **({"gain": np.swapaxes(gains, 0, 1)} if meter else {}))


def tell(path, *, joint=False):
    with np.load(path) as z:
        v, times, labels = z["values"], z["times"], z["labels"]
    # The two one-group means differ by roundoff when used for growth.
    if joint:
        np.testing.assert_allclose(v[14], v[-1], atol=1e-12, rtol=0)
    else:
        np.testing.assert_array_equal(v[14], v[-1])
    assert (v[:, :, 0] == v[:1, :, 0]).all()
    err, stock, delta, distance = score(v[:, :, None, [7, 1, 2, 3, 4, 5, 6]])
    for method, first in (("trait", 1), ("response", 15)):
        ids = [0, *range(first, first+14)]
        counts = np.array([len(np.unique(labels[i])) for i in ids])
        np.testing.assert_array_equal(counts, np.arange(15, 0, -1))
        print(method, "patch-years/s", np.rint(9*290/times[ids, 1:].mean(1)))
        for name, cols in (("late", [0]), ("quiet", [1, 2]), ("browse", [3, 4, 7, 8]),
                           ("remove", [5, 6, 9, 10]), ("short", list(range(1, 11))), ("all", list(range(11)))):
            worst = err[ids, 0][:, cols].max((1, 2))
            print(name, [counts[w <= .10].tolist() for w in (*worst.T, worst.max(1))])
            print("worst by count", worst.max(1).round(5))
        for count, i in zip(counts, ids):
            e = err[i, 0]
            t, s, m = np.unravel_index(e.argmax(), e.shape)
            idx = (i, slice(None), 0, t, s)
            print(method, count, t, s, m, e.max().round(5),
                  np.column_stack([stock[0, :, 0, t, s], delta[idx], distance[idx]]).round(4))


if __name__ == "__main__":
    if sys.argv[1:] in (["pilot"], ["grow"]):
        grow(sys.argv[1] == "pilot")
    elif len(sys.argv) == 3 and sys.argv[1] == "tell":
        tell(sys.argv[2])
    else:
        sys.exit("pilot | grow | tell pools.npz")
