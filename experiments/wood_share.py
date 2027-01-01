"""Building #1. How would a stand's wood have to be shared between big and small trees to give the reserves' spread of growth, and what slows the leading ash and oak? (wood_share.yaml)

uv run python experiments/wood_share.py run WOOD SEED     (WOOD lowland | lakes: oak_first.py's mixed woods at the preset's middle; OAK_OUT, ~/tmp/share)
uv run python experiments/wood_share.py share RESERVES.csv     (the librarian's thin-tree-growth.csv)
uv run python experiments/wood_share.py leaders RESERVES.csv

Sums on trees from 7 cm, year by year, with every neighbour as it was. share: a tree's part of the wood its stand may make is multiplied by (thickness over the stand's mean)^p;
what the stand's trees from 7 cm make together is kept, no tree passes its own pace, and p is fitted on beech of the lowland wood alone.
"""
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np
import oak_first as O
from stopped_trees import STEPS

OUT = Path(os.environ.get("OAK_OUT", Path.home() / "tmp/share"))
SPELLS, KINDS = (100, 150, 200, 300, 400, 500), ("beech", "oak", "pine", "ash")
YEARLY = ("d", "pace", "base", "light", "warmth", "drought", "wet", "may", "want", "met", "crown", "leaf_lit")
COLS = ("0_to_0.03", "0.03_to_0.1", "0.1_to_0.2", "0.2_to_0.3", "0.3_to_0.5", "over_0.5")
SIDES = {"thin": (0, 1, ("under 0.5", "0.5 to 0.75", "0.75 to 1")), "thick": (1, 99, ("1 to 1.5", "over 1.5"))}


def run(wood, seed):
    import jax
    import jax.numpy as jnp

    from weald.processes import rates
    on, seen, cuts, budget, join = [False], [], [], rates.light_budget, rates.combine

    def joined(fs, how):
        if len(fs) == 4:
            cuts[:] = fs
        return join(fs, how)

    def watched(h, n, g, L, p, frac_ndim, floor, area, rsds, dd=None, leaf=None):
        s = budget(h, n, g, L, p, frac_ndim, floor, area, rsds, dd=dd, leaf=leaf)
        d, lead = rates.stem_dbh(h, p), lambda x: x.reshape(x.shape + (1,) * (h.ndim - x.ndim))
        want = n * rates.GB_FORM * jnp.pi / 40000 * ((d + dd)**2 * (h + g) - d**2 * h)
        w = n * (rates.leaf_area(h, p, p["fol94_a1"], p["fol94_a2"]) if leaf is None else leaf) * L
        caught = lead(rates.GB_PAR * rsds * 365.0 * (1 - floor) * area) * w / jnp.maximum(w.sum(tuple(range(frac_ndim, w.ndim)), keepdims=True), 1e-12)
        may = caught * p["gb_eps"] * p.get("gb_scale", rates.GB_SCALE) * jnp.clip(1 - p.get("gb_fall", rates.GB_FALL) * h / p["h_max"], 0.0, 1.0)
        base = rates.dbh_increment(d, h, p["h_max"], rates.f_h(h, p["h_max"], p["s_min"] + p["s_e1"] * (1 - L)), p["kg_g1"], 1.0)
        light = rates.light_response_94(L, p["kla94"])
        out = (d, dd, base, light, *cuts[1:], may, want, s, rates.crown_area(h, p) * n, w)
        jax.debug.callback(lambda *a: seen.append([np.array(x) for x in a]) if on[0] else None, *(jnp.broadcast_to(x, h.shape) for x in out))
        return s
    rates.light_budget, rates.combine = watched, joined
    t0, r = time.time(), O.make(wood, "ruler", seed)
    m = r.model
    assert m.cfg.combine == "square_root" and m.cfg.wet_combine == "inside"
    st, names, live = O.sow(r, wood, seed), list(r.lib.names), m.live(r.params)

    @jax.jit
    def size(st):
        h, n, q, _ = m._elements(st, live)
        return h, rates.stem_dbh(h, q)

    def read(st):
        h, d = (np.asarray(x, float).reshape(-1, O.SLOTS) for x in size(st))
        return h, d, np.asarray(st["n"]).reshape(-1, O.SLOTS), np.asarray(st["tx"]).reshape(-1, O.SLOTS)
    still, yearly, year = [], [], 0
    for k, at in enumerate(SPELLS):
        st = r.run(range(year, at), state=st, seed=seed, continuing=year > 0)[0]
        h, d, n, tx = read(st)
        seen.clear()
        on[0] = True
        st = r.run(range(at, at + 10), state=st, seed=seed, continuing=True)[0]
        jax.effects_barrier()
        on[0], year = False, at + 10
        _, d1, n1, tx1 = read(st)
        big = (n > 0) & (d >= 7)
        dq = np.sqrt((d**2 * big).sum(1) / np.maximum(big.sum(1), 1))
        i, j = np.nonzero(big)
        kept = (n1 > 0) & (tx1 == tx) & (d1 >= d - 1e-4)
        y = np.array([[x.reshape(-1, O.SLOTS)[i, j] for x in row] for row in seen], np.float32)  # years, columns, trees
        assert y.shape[:2] == (10, len(YEARLY))
        gap = np.abs(np.clip(y[:, 7] / np.maximum(y[:, 8], 1e-15), 0, 1) - y[:, 9])[:, kept[i, j]].max()
        still.append(np.c_[np.full(len(i), at), 1000 * k + i, tx[i, j], d[i, j], d[i, j] / dq[i], h[i, j], (d1 - d)[i, j] / 10, kept[i, j]])
        yearly.append(y)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{wood}-{seed}.npz", still=np.concatenate(still), yearly=np.concatenate(yearly, 2), names=names)
    print(wood, seed, f"{len(np.concatenate(still))} trees; the wood limit met by own sum within {gap:.5f}; {time.time() - t0:.0f} s", flush=True)


def load(wood):
    for path in sorted(OUT.glob(f"{wood}-[0-9].npz")):
        z = np.load(path)
        yield z["still"], dict(zip(YEARLY, z["yearly"].astype(float).swapaxes(0, 1))), list(z["names"])


def reserves(path):
    want = {(x["kind"], x["dbh_over_dq"]): x for x in csv.DictReader(open(path)) if x["plots_taken"] == "all plots, read to mm"}
    out = {}
    for kind in KINDS:
        for side, (_, _, rows) in SIDES.items():
            v = np.sum([[float(want[kind, k][c]) + (c == COLS[0]) * float(want[kind, k]["exactly_0"]) for c in COLS] for k in rows if (kind, k) in want], 0)
            out[kind, side] = 100 * v / v.sum()
    return out


def steps(d, g):
    return 100 * np.histogram(np.maximum(np.round((d + 11 * g) * 10) - np.round(d * 10), 0) / 110, STEPS)[0] / max(len(g), 1)


def shared(y, stand, weight):
    """Each tree's growth a year with its part of the wood times weight, the stand's sum kept: one factor a stand, found by halving."""
    made, may = np.minimum(y["want"] * y["met"], y["want"]), y["may"] * weight
    who = np.unique(stand, return_inverse=True)[1]
    out = np.empty_like(made)
    for t in range(len(made)):
        whole = np.bincount(who, made[t])
        low, high = np.full(len(whole), -30.0), np.full(len(whole), 30.0)
        for _ in range(60):
            mid = (low + high) / 2
            over = np.bincount(who, np.minimum(y["want"][t], may[t] * np.exp(mid)[who])) > whole
            low, high = np.where(over, low, mid), np.where(over, mid, high)
        out[t] = np.minimum(y["want"][t], may[t] * np.exp(high)[who]) / np.maximum(y["want"][t], 1e-15)
    return (y["pace"] * out).mean(0)


def spread(zs, ways, real, kinds=KINDS):
    """{way: {(kind, side): steps}} over the seeds together."""
    got = {w: [shared(y, a[:, 1], f(a, y)) if f else (y["pace"] * y["met"]).mean(0) for a, y, _ in zs] for w, f in ways.items()}
    out = {}
    for w, gs in got.items():
        for kind in kinds:
            for side, (lo, hi, _) in SIDES.items():
                pick = [(a[:, 2] == n.index(kind)) & (a[:, 7] > 0) & (a[:, 4] >= lo) & (a[:, 4] < hi) for a, _, n in zs]
                v = steps(np.concatenate([a[q, 3] for (a, _, _), q in zip(zs, pick)]), np.concatenate([g[q] for g, q in zip(gs, pick)]))
                out[w, kind, side] = v, abs(v - real[kind, side]).sum() / 2
    return out


def share(path):
    real, zs = reserves(path), list(load("lowland"))
    power = {f"p {p:g}": (lambda a, y, p=p: a[:, 4][None]**p) for p in np.arange(0, 4.01, .25)}
    fit = spread(zs, power, real, ("beech",))
    off = {w: fit[w, "beech", "thin"][1] + fit[w, "beech", "thick"][1] for w in power}
    best = min(off, key=off.get)
    print("fitted on lowland beech alone, thin and thick off together: " + ", ".join(f"{w[2:]}: {v:.0f}" for w, v in off.items()) + f"; best p {best[2:]}")
    crown = {"by lit crown area": lambda a, y: np.maximum(y["crown"] * y["light"], 1e-12) / np.maximum(y["leaf_lit"], 1e-12)}
    for wood in ("lowland", "lakes"):
        zs = list(load(wood))
        if zs:
            got = spread(zs, {"now": None, best: power[best]} | crown, real)
            for kind in KINDS:
                for side in SIDES:
                    print(f"\n{wood}, {kind}, {side}: reserves " + " ".join(f"{x:3.0f}" for x in real[kind, side]))
                    for w in ("now", best, *crown):
                        v, o = got[w, kind, side]
                        print(f"  {w:18s} " + " ".join(f"{x:3.0f}" for x in v) + f" | off by {o:.0f}")


def leaders(path):
    """Trees over the mean: each cut's own part, and the share gaining over 0.3 cm a year with that one lifted."""
    real = reserves(path)
    for wood in ("lowland", "lakes"):
        zs = list(load(wood))
        for kind in KINDS if zs else ():
            rows = []
            for a, y, names in zs:
                q = (a[:, 2] == names.index(kind)) & (a[:, 7] > 0) & (a[:, 4] >= 1)
                y = {k: v[:, q] for k, v in y.items()}
                f = {k: np.maximum(y[k], 1e-9)**.5 for k in ("light", "warmth", "drought", "wet")}
                own = y["pace"].sum(0) / np.maximum((y["base"] * f["light"] * f["warmth"] * f["drought"] * f["wet"]).sum(0), 1e-9)
                lifts = {"now": y["pace"] * y["met"], "no wood limit": y["pace"]}
                for k, v in f.items():
                    best = {"light": np.nanmax(v)}.get(k, 1.0)
                    more = y["pace"] * best / v
                    lifts[f"full {k}"] = np.minimum(more, y["pace"] * y["may"] / np.maximum(y["want"], 1e-15))
                    lifts[f"full {k}, no limit"] = more
                lifts["every cut lifted, size left"] = y["base"] * own * np.nanmax(f["light"])
                rows.append((a[q, 3], a[q, 5], [v.mean(0) for v in f.values()], {k: v.mean(0) for k, v in lifts.items()}, y["met"].mean(0)))
            d, h = (np.concatenate([x[i] for x in rows]) for i in (0, 1))
            print(f"\n{wood}, {kind}, {len(d)} trees over the mean, middle {np.median(d):.0f} cm, {np.median(h):.0f} m; reserves over 0.3: {real[kind, 'thick'][4:].sum():.0f} %")
            print("  growth times, middle tree: " + ", ".join(f"{k} {np.median(np.concatenate([x[2][i] for x in rows])):.2f}" for i, k in enumerate(("light", "warmth", "drought", "wet")))
                  + f", wood limit {np.median(np.concatenate([x[4] for x in rows])):.2f}")
            print("  over 0.3 cm a year, %, and middle gain: " + "; ".join(f"{k} {100 * (v >= .3).mean():.0f}, {np.median(v):.2f}" for k in rows[0][3] for v in [np.concatenate([x[3][k] for x in rows])]))


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"] and len(sys.argv) == 4 and sys.argv[2] in ("lowland", "lakes"):
        run(sys.argv[2], int(sys.argv[3]))
    elif sys.argv[1:2] in (["share"], ["leaders"]) and len(sys.argv) == 3:
        {"share": share, "leaders": leaders}[sys.argv[1]](sys.argv[2])
    else:
        sys.exit(__doc__)
