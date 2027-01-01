"""Building #1. How many of a wood's trees have stopped growing, by thickness over their stand's mean, and what stopped them? (stopped_trees.yaml)

uv run python experiments/stopped_trees.py run WOOD SEED     (WOOD mixed | oak | beech; OAK_OUT, ~/tmp/stopped)
uv run python experiments/stopped_trees.py table
uv run python experiments/stopped_trees.py light RESERVES.csv     (light entering plainly, a soft foot, and both, beside the librarian's thin-tree-growth.csv)

mixed: oak_first.py's lowland wood at the preset's middle, gales on, ten-year spells from years 100, 150, 200, 300, 400, 500, as the reserves are old, mixed and uneven.
oak, beech: oak_pace.py's planted benches, 10,000 a hectare, spells from years 32 and 50. Growth is a tree's mean over ten years, trees from 7 cm alive at both ends.
Each lift is worked out tree by tree and year by year with all else as it was: no shade cut; no dead stop (under 20 % light the light factor
runs straight to nought); no wood limit. The wood limit is worked out afresh for the growth a lift gives back: a tree that does not grow meets no limit.
"""
import os
import sys
import time
from pathlib import Path

import dark_floor as D
import numpy as np
import oak_first as O

OUT = Path(os.environ.get("OAK_OUT", Path.home() / "tmp/stopped"))
SPELLS = {"mixed": (100, 150, 200, 300, 400, 500), "oak": (32, 50), "beech": (32, 50)}
LIFTS = ("as it is", "no shade cut", "no dead stop", "no wood limit", "no dead stop and wood shared by leaf, lit or not", "no shade cut nor wood limit")
REL, STEPS = (0, .5, .75, 1, 1.5, 99), (-9, .03, .1, .2, .3, .5, 99)


def run(wood, seed):
    import jax

    from weald.processes import rates
    on, seen, budget = [False], [], rates.light_budget

    def watched(h, n, g, L, p, frac_ndim, floor, area, rsds, dd=None, leaf=None):
        s = budget(h, n, g, L, p, frac_ndim, floor, area, rsds, dd=dd, leaf=leaf)
        d = rates.stem_dbh(h, p)
        fh = rates.f_h(h, p["h_max"], p["s_min"] + p["s_e1"] * (1 - L))

        sun = rates.light_response_94(L * 0 + 1.0, p["kla94"])  # over 1 for light-lovers; _R_out holds its root

        def gain(light):  # the square-root rule: growth in full light, times the root of the light factor over full light's
            return rates.dbh_increment(d, h, p["h_max"], fh, p["kg_g1"], p["_R_out"] * (light / sun)**.5)
        f = rates.light_response_94(L, p["kla94"])
        soft = jax.numpy.where(L < .2, rates.light_response_94(L * 0 + .2, p["kla94"]) * L / .2, f)
        plain, both = gain(f**2), gain(soft**2)  # light entering as it is, not under the root
        lit, soft = gain(sun), gain(soft)

        def held(got, light):
            return got * budget(h, n, fh * got, light, p, frac_ndim, floor, area, rsds, dd=got, leaf=leaf)
        jax.debug.callback(lambda *a: seen.append([np.array(x) for x in a]) if on[0] else None, dd * s, gain(f) * s, held(lit, L), held(soft, L), dd, held(soft, L * 0 + 1.0), lit, held(plain, L), held(both, L), L)
        return s
    rates.light_budget = watched
    if wood != "mixed":
        O.gusts = D.calm
    t0, r = time.time(), O.make("lowland", "ruler", seed)
    m = r.model
    assert m.cfg.combine == "square_root" and m.cfg.allometry == "light" and m.cfg.kg_rule == "g1" and m.cfg.kla_source != "treepars2"
    if wood == "mixed":
        st = O.sow(r, "lowland", seed)
    else:
        st = r.init_state(0)
        st, _ = r.plant(st, wood, 900 * (np.asarray(st["frac"]) > 0), 2.0, seed=seed, year=0)
    live, names = m.live(r.params), list(r.lib.names)

    @jax.jit
    def size(st):
        h, n, q, _ = m._elements(st, live)
        return h, rates.stem_dbh(h, q)

    def read(st):
        h, d = (np.asarray(x, float).reshape(-1, O.SLOTS) for x in size(st))
        return h, d, np.asarray(st["n"]).reshape(-1, O.SLOTS), np.asarray(st["tx"]).reshape(-1, O.SLOTS)
    rows, year = [], 0
    for at in SPELLS[wood]:
        st = r.run(range(year, at), state=st, seed=seed, continuing=year > 0)[0]
        h, d, n, tx = read(st)
        seen.clear()
        on[0] = True
        st = r.run(range(at, at + 10), state=st, seed=seed, continuing=True)[0]
        jax.effects_barrier()
        on[0], year = False, at + 10
        h1, d1, n1, tx1 = read(st)
        big = (n > 0) & (d >= 7)
        dq = np.sqrt((d**2 * big).sum(1) / np.maximum(big.sum(1), 1))
        keep = big & (n1 > 0) & (tx1 == tx) & (d1 >= d - 1e-4)
        own, again, *lifts, L = (np.array([np.broadcast_to(x[i], x[0].shape).reshape(-1, O.SLOTS) for x in seen]) for i in range(10))
        assert len(own) == 10
        own_pace = np.where(again.sum(0) > 1e-6, own.sum(0) / np.maximum(again.sum(0), 1e-6), 1.0)  # each tree's own vigour, which the sums leave out
        again = again * own_pace
        lifts = [x if i == 2 else x * own_pace for i, x in enumerate(lifts)]
        g = [(d1 - d) / 10, *(x.mean(0) for x in (own, again, *lifts))]
        i, j = np.nonzero(keep)
        rows.append(np.c_[np.full(len(i), at), tx[i, j], d[i, j], d[i, j] / dq[i], h[i, j], *(x[i, j] for x in g), L.mean(0)[i, j], i])
        print(wood, seed, at, f"trees {len(i)}, thickness gained as met by own sum: {np.corrcoef(g[0][keep], g[1][keep])[0, 1]:.4f}, and by the sum with light {np.corrcoef(g[1][keep], g[2][keep])[0, 1]:.4f},"
              f" mean gap {np.abs(g[1] - g[2])[keep].mean():.4f} cm, {time.time() - t0:.0f} s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{wood}-{seed}.npz", rows=np.concatenate(rows), names=names)


def table():
    for wood in SPELLS:
        zs = [np.load(p) for p in sorted(OUT.glob(f"{wood}-[0-9].npz"))]
        if not zs:
            continue
        names, z = list(zs[0]["names"]), np.concatenate([x["rows"] for x in zs])
        for kind in ("beech", "oak", "pine", "ash"):
            k = z[z[:, 1] == names.index(kind)] if kind in names else z[:0]
            if len(k) < 30:
                continue
            print(f"\n{wood}, {kind}: {len(k)} trees, {len(zs)} seeds; stopped by spell " + ", ".join(f"{a}: {100 * (k[k[:, 0] == a][:, 5] < .03).mean():.0f} % of {(k[:, 0] == a).sum()}" for a in SPELLS[wood] if (k[:, 0] == a).any()))
            for lo, hi in (*zip(REL, REL[1:]), (0, 1), (0, 99)):
                q = k[(k[:, 3] >= lo) & (k[:, 3] < hi)]
                if len(q):
                    print(f"  {lo:>4}-{hi:<4} {len(q):6d} trees | % by growth under .03 .1 .2 .3 .5 and over: " + " ".join(f"{100 * x / len(q):3.0f}" for x in np.histogram(q[:, 5], STEPS)[0]))
            q = k[k[:, 5] < .03]
            if len(q):
                print("  stopped trees still stopped, %: " + ", ".join(f"{t} {100 * (q[:, c] < .03).mean():.0f}" for t, c in zip(LIFTS, (7, 8, 9, 10, 11, 12)))
                      + f" | light at the top, middle stopped tree {100 * np.median(q[:, 15]):.0f} %, under 8 %: {100 * (q[:, 15] < .08).mean():.0f} %")
                print("    and the middle one would then gain, cm a year: " + ", ".join(f"{t} {np.median(q[:, c]):.3f}" for t, c in zip(LIFTS, (7, 8, 9, 10, 11, 12))))


def light(path):
    """Steps of growth under each way for light to enter, weald's trees read to the millimetre, and half the summed gaps from the reserves."""
    import csv
    want = {(x["kind"], x["dbh_over_dq"]): x for x in csv.DictReader(open(path)) if x["plots_taken"] == "all plots, read to mm"}
    cols = ("0_to_0.03", "0.03_to_0.1", "0.1_to_0.2", "0.2_to_0.3", "0.3_to_0.5", "over_0.5")
    sides = {"thin": (0, 1, ("under 0.5", "0.5 to 0.75", "0.75 to 1")), "thick": (1, 99, ("1 to 1.5", "over 1.5"))}
    ways = {"as it is": 7, "no root": 13, "soft foot": 9, "both": 14}
    for wood in SPELLS:
        zs = [np.load(p) for p in sorted(OUT.glob(f"{wood}-[0-9].npz"))]
        names, z = list(zs[0]["names"]), np.concatenate([x["rows"] for x in zs])
        for kind in ("beech", "oak", "pine", "ash") if wood == "mixed" else (wood,):
            for side, (lo, hi, rows) in sides.items():
                q = z[(z[:, 1] == names.index(kind)) & (z[:, 3] >= lo) & (z[:, 3] < hi)]
                real = np.sum([[float(want[kind, k][c]) + (c == cols[0]) * float(want[kind, k]["exactly_0"]) for c in cols] for k in rows if (kind, k) in want], 0)
                real = 100 * real / real.sum()
                print(f"\n{wood}, {kind}, {dict(thin="thinner", thick="thicker")[side]} than the mean, {len(q)} trees" + (": reserves " + " ".join(f"{x:3.0f}" for x in real) if wood == "mixed" else ""))
                for w, c in ways.items():
                    g = np.maximum(np.round((q[:, 2] + 11 * q[:, c]) * 10) - np.round(q[:, 2] * 10), 0) / 110
                    got = 100 * np.histogram(g, STEPS)[0] / len(g)
                    print(f"  {w:10s} " + " ".join(f"{x:3.0f}" for x in got) + f" | over 0.3: {got[4:].sum():3.0f} | middle {np.median(q[:, c]):.3f} cm a year" + (f" | off by {abs(got - real).sum() / 2:.0f}" if wood == "mixed" else ""))


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"] and len(sys.argv) == 4 and sys.argv[2] in SPELLS:
        run(sys.argv[2], int(sys.argv[3]))
    elif sys.argv[1:] == ["table"]:
        table()
    elif sys.argv[1:2] == ["light"] and len(sys.argv) == 3:
        light(sys.argv[2])
    else:
        sys.exit(__doc__)
