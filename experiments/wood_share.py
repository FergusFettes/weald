"""Building #1. How would a stand's wood have to be shared between big and small trees to give the reserves' spread of growth, and what slows the leading ash and oak? (wood_share.yaml)

uv run python experiments/wood_share.py run WOOD SEED     (WOOD lowland | lakes: oak_first.py's mixed woods at the preset's middle; OAK_OUT, ~/tmp/share)
uv run python experiments/wood_share.py share RESERVES.csv     (the librarian's thin-tree-growth.csv)
uv run python experiments/wood_share.py leaders RESERVES.csv
uv run python experiments/wood_share.py last RESERVES.csv     (ash_stop.yaml: lit crown and light without the root, and ash's stop from 2 to 6.5 %)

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
YEARLY = ("d", "pace", "base", "light", "warmth", "drought", "wet", "may", "want", "met", "crown", "leaf_lit", "L", "sun", "fh", "number")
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
        out = (d, dd, base, light, *cuts[1:], may, want, s, rates.crown_area(h, p) * n, w,
               L, rates.light_response_94(L * 0 + 1.0, p["kla94"]), rates.f_h(h, p["h_max"], p["s_min"] + p["s_e1"] * (1 - L)), n)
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


def grown(a, y, root=True, crown=False, ash=None, stop=None):
    """Each tree's growth a year with light in under the root or plainly, the stand's caught light shared by lit leaf or by lit crown (crown area x light),
    and ash's light curve drawn out to reach nought at stop, its full light kept. What the stand catches stays; a tree makes the less of what it wants and may."""
    from weald.processes.rates import GB_FORM, light_response_94
    f = y["light"]
    if stop is not None:
        q, zero = a[:, 2] == ash, .0654  # kLa 6, between eqs. 3.22 and 3.23
        L, f = y["L"][:, q], f.copy()
        f[:, q] = np.where(L > stop, np.asarray(light_response_94(zero + (L - stop) * (1 - zero) / (1 - stop), 6.0)), 0)
    others = (y["warmth"] * y["drought"] * y["wet"])**.5
    usual = y["base"] * (y["light"])**.5 * others
    own = np.where(usual.sum(0) > 1e-6, y["pace"].sum(0) / np.maximum(usual.sum(0), 1e-6), 1.0)
    pace = y["base"] * others * own * (f**.5 if root else f)
    h = a[:, 5] + np.r_[np.zeros((1, len(a))), np.cumsum(y["fh"] * y["pace"] * y["met"], 0)[:-1]]
    want = y["number"] * GB_FORM * np.pi / 40000 * ((y["d"] + pace)**2 * (h + y["fh"] * pace) - y["d"]**2 * h)
    may = y["may"]
    if crown:
        who = np.unique(a[:, 1], return_inverse=True)[1]
        lit = y["crown"] * y["L"]
        part = np.array([(c / np.bincount(who, c)[who]) / np.maximum(w / np.bincount(who, w)[who], 1e-15) for c, w in zip(lit, y["leaf_lit"])])
        may = may * part
    return pace * np.clip(may / np.maximum(want, 1e-15), 0, 1)


def power(zs, gains, kind, pool=8):
    """The librarian's count (tools/gain-by-size.py): in one plot and spell, 30 trees of the kind or more, sorted by trunk area at the later visit,
    the slope of log mean gain on log mean trunk area over the five fifths. A plot is pool patches of 0.09 ha side by side; for oak, which is thin on the ground, all 64."""
    out, fifths = [], []
    for (a, _, names), g in zip(zs, gains):
        q = (a[:, 2] == names.index(kind)) & (a[:, 7] > 0)
        plot = a[:, 1] // 1000 * 1000 + a[:, 1] % 1000 // pool
        for p in np.unique(plot[q]):
            k = q & (plot == p)
            if k.sum() < 30:
                continue
            d0, d1 = a[k, 3], a[k, 3] + 10 * g[k]
            o = np.argsort(d1, kind="stable")
            area, more = (np.pi / 4 * d1**2)[o], (np.pi / 40 * (d1**2 - d0**2))[o]
            A, G = (np.array([x[i].mean() for i in np.array_split(np.arange(len(o)), 5)]) for x in (area, more))
            if (G > 0).sum() >= 4:
                out.append(np.polyfit(np.log(A[G > 0]), np.log(G[G > 0]), 1)[0])
                fifths.append(100 * G / A)
    return np.array(out), np.array(fifths)


def last(path):
    """Steps and gaps for each way, and heartwood's marks; then how ash alone turns with its stop."""
    real = reserves(path)
    ways = {"now": {}, "no root": {"root": False}, "lit crown": {"crown": True}, "no root, lit crown": {"root": False, "crown": True}}
    for wood in ("lowland", "lakes"):
        zs = list(load(wood))
        if not zs:
            continue
        gap = np.concatenate([(grown(a, y) - y["pace"] * y["met"]).mean(0)[a[:, 7] > 0] for a, y, _ in zs])
        print(f"\n{wood}: growth by these sums as it is, less the run's own: mean {gap.mean():.5f}, widest {abs(gap).max():.4f} cm a year")
        got = {w: [grown(a, y, **k).mean(0) for a, y, _ in zs] for w, k in ways.items()}

        def line(gs, kind, side, zs=zs):
            lo, hi, _ = SIDES[side]
            pick = [(a[:, 2] == n.index(kind)) & (a[:, 7] > 0) & (a[:, 4] >= lo) & (a[:, 4] < hi) for a, _, n in zs]
            v = steps(np.concatenate([a[q, 3] for (a, _, _), q in zip(zs, pick)]), np.concatenate([g[q] for g, q in zip(gs, pick)]))
            return v, abs(v - real[kind, side]).sum() / 2
        for kind in KINDS:
            for side in SIDES:
                print(f"{wood}, {kind}, {side}: reserves " + " ".join(f"{x:3.0f}" for x in real[kind, side]))
                for w in ways:
                    v, o = line(got[w], kind, side)
                    print(f"  {w:20s} " + " ".join(f"{x:3.0f}" for x in v) + f" | over 0.3: {v[4:].sum():3.0f} | off by {o:.0f}")
        for kind in KINDS:
            for w in ways:
                for pool in (64,) if kind == "oak" else (8, 4) if w == "now" else (8,):
                    v, f = power(zs, got[w], kind, pool)
                    print(f"{wood}, {kind}, power of gain on trunk area, {w}, plots of {.09 * pool:.2f} ha: " + (f"{np.median(v):.2f} ({v.min():.2f} to {v.max():.2f}), {len(v)} plots; % a year by fifth "
                          + " ".join(f"{x:.1f}" for x in np.median(f, 0)) if len(v) else "none with 30 trees"))
        for w, k in ways.items():
            row = []
            for stop in (.02, .031, .04, .05, .0654):
                gs = [grown(a, y, ash=n.index("ash"), stop=stop, **k).mean(0) for a, y, n in zs]
                (v, o), (u, q) = line(gs, "ash", "thin"), line(gs, "ash", "thick")
                row.append(f"{100 * stop:.1f} %: {v[0]:.0f}, {o:.0f}, {u[4:].sum():.0f}, {q:.0f}")
            print(f"{wood}, ash's stop, {w} (thin stopped %, thin off by, thick over 0.3 %, thick off by): " + "; ".join(row))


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
    elif sys.argv[1:2] in (["share"], ["leaders"], ["last"]) and len(sys.argv) == 3:
        {"share": share, "leaders": leaders, "last": last}[sys.argv[1]](sys.argv[2])
    else:
        sys.exit(__doc__)
