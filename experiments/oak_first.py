"""Building #9. Which step loses oak on the boxes preset: young entering, waiting, or growing up? (oak_first.yaml)

8 x 8 stands of 30 m with wrapped edges, 14 kinds, each stand begun with one kind on a tenth of its ground, 600 years.
Woods: lakes (GAP 13's bench: 8.5 C, 1,800 mm, its gusts + 10 m/s), nobeech (the same without beech), lowland (ash_waiting's).

uv run python experiments/oak_first.py run WOOD ARM SEED [YEARS [STEP]]   (a file into ~/tmp/oak-first)
uv run python experiments/oak_first.py table [WOOD]                (what those lines say)

ARM: today | entry (oak's young a m2 of crown 0.065, not 0.0028, the preset's high end before 1 January 2027) | gaps (a stand's stems over 5 m felled once in 100 years)
| both | gaps_clean, both_clean (gaps fell the small stems too) | gaps_swap, both_swap (stands shade their neighbours)
| low, ruler, low_gaps, ruler_gaps (every kind at the preset's low end; at one ruler's middle, rates.YOUNG_MIDDLE)
| middle, middle_entry, middle_gaps, middle_both (every kind's young at the middle of its own count, not the preset's high end)
"""
import os
import sys
import time
from pathlib import Path

import ash_tolerance as A
import jax
import numpy as np

OUT = Path(os.environ.get("OAK_OUT", Path.home() / "tmp/oak-first"))
M, YEARS, CELL, SLOTS, BIG = 8, 600, 30.0, 4096, 7.0
WOODS = {"lakes": (8.5, 5.5, 1800.0), "nobeech": (8.5, 5.5, 1800.0), "lowland": (9.5, 6.2, 750.0)}
OLD_OAK = True  # every arm here and in the benches built on this file ran at the preset's oak before 1 January 2027, 0.0012 | 0.002 | 0.0028, and is pinned to it; oak_preset.py turns this off
OLD_LEAF = True  # every arm here and in the benches built on this file up to boxes@1cf1b502 ran with birch's old leaf (leaf_stem="off"); oak_edge.py --current turns this off
OAK = {"young_oak": "by_seeds"}
GAPS = {"disturbance": "storm+reset", "reset_besides_wind": 100.0, "reset_spares_below": 5.0}
CLEAN, SWAP = {"reset_spares_below": 0.0}, {"side_light": "swap"}
ARMS = {"today": {}, "entry": OAK, "gaps": GAPS, "both": OAK | GAPS, "gaps_clean": GAPS | CLEAN, "both_clean": OAK | GAPS | CLEAN,
        "gaps_swap": GAPS | SWAP, "both_swap": OAK | GAPS | SWAP}
# Every kind at the middle of its own count (young-ruler-1.csv); rowan as hazel, as the preset lends it. Oak by young_oak: 0.002 or 0.065
MIDDLE = {"young_m2": (("pine", 0.19), ("birch", 0.38), ("rowan", 0.11), ("aspen", 0.0023), ("willow", 0.04), ("alder", 0.33), ("hazel", 0.11),
                       ("juniper", 0.05), ("holly", 0.05), ("ash", 0.11), ("elm", 0.036), ("beech", 0.3), ("lime", 0.05)), "young_oak": "counted"}
ARMS |= {"low": {"young_end": "low"}, "ruler": {"young_end": "middle"}, "low_gaps": {"young_end": "low"} | GAPS, "ruler_gaps": {"young_end": "middle"} | GAPS}  # one_ruler.yaml: today is the high end; ruler is MIDDLE with rowan at 0.042
ARMS |= {"middle": MIDDLE, "middle_entry": MIDDLE | OAK, "middle_gaps": MIDDLE | GAPS, "middle_both": MIDDLE | OAK | GAPS}
STEPS = ("landed", "offered", "past_light", "let_in", "past_1.3m", "past_7cm")
SHOW = ("oak", "ash", "beech", "birch", "elm")
LEAF_M = ((0, 5), (5, 15), (15, None))  # m; trees enter at 1.3
EARLY, LATE = slice(100, 300), slice(300, 600)


def gusts(wood, seed):
    """One gust a year, and the 50-year gust. Lakes: bench_box/cell.py's Gumbel (30 m/s in 10 years, 43 in 300) + 10 m/s."""
    def g(t):
        return -np.log(-np.log(1 - 1 / t))
    if wood == "lowland":
        low, scale = A.GUST_50 - A.GUST_SCALE * g(50), A.GUST_SCALE
    else:
        scale = 13.0 / (g(300) - g(10))
        low = 40.0 - scale * g(10)
    return np.random.default_rng([9, seed]).gumbel(low, scale, 1000), low + scale * g(50)


def make(wood, arm, seed):
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.processes.rates import old_oak
    from weald.run.boxes import BOXES
    from weald.taxa.library import load
    t, amp, rain = WOODS[wood]
    g = SyntheticGround.sites([dict(t_mean=t, t_amp=amp, precip=rain)] * M, patches=M, cell_m=CELL)
    blow, blow_50 = gusts(wood, seed)

    def forcing(years, read=g.forcing):
        f, yy = dict(read(years)), np.asarray(list(years))
        for k, v in f.items():
            if np.ndim(v) >= 4 and np.shape(v)[3] == len(g.classes):
                f[k] = np.ascontiguousarray(np.asarray(v)[:, :, :, [1]])
        sh = np.shape(f["t_cold"])
        return f | {"site_fraction": np.ones(sh + (1,)), "gust": np.broadcast_to(blow[yy][:, None, None, None], sh + (1,)).copy(),
                    "gust_50": np.full(sh + (1,), blow_50)}
    ground = type("G", (), {"pet_form": g.pet_form, "grid": g.grid, "classes": (g.classes[1],), "static": g.static,
                            "forcing": staticmethod(forcing), "accept": staticmethod(lambda *a: None)})()
    cfg = {k: v for k, v in BOXES.items() if not k.startswith(("exposure_", "esc_"))}  # flat ground: no exposure
    cfg |= dict(drought_slopes=g.pet_form, light_even=True, young_end="high", seedling_end="lowland", edges="wrapped", seed_rain=0.0,
                climate="fixed", wet_rule="limits", slots=SLOTS, observe_entry=True, observe_light=True) | ARMS[arm]
    if OLD_OAK:
        cfg |= old_oak(cfg["young_end"], kinds(wood), cfg)
    if OLD_LEAF and "leaf_stem" not in ARMS[arm]:
        cfg |= {"leaf_stem": "off"}
    return runner("individuals", ground, lib=load("british15").subset(kinds(wood)), **cfg)


def kinds(wood):
    return [k for k in A.KINDS if wood != "nobeech" or k != "beech"]


def sow(r, wood, seed):
    A_KINDS, A.KINDS = A.KINDS, kinds(wood)
    try:
        return A.sow(r, M, seed)
    finally:
        A.KINDS = A_KINDS


def even(n, d, tx, over, rng):
    """Single trees to take so that each kind and each thickness loses the same share, over m2-alike of trunk in all: every 1/share-th tree, ordered by kind, then thickness."""
    at = np.flatnonzero(n > 0)
    at = at[np.lexsort((d.ravel()[at], tx.ravel()[at]))]
    share = over / (d.ravel()[at] ** 2).sum() if over > 0 else 0.0
    i = np.arange(len(at)) * share + rng.random()
    return at[np.floor(i + share) > np.floor(i)]


def run(wood, arm, seed, years=YEARS, step=5, then=None, name=None, thin=None, evenly=None):
    """step: years between looks at single trees; a tree that passes 7 cm and dies between two looks is missed.
    then: (year, arm) from which another arm's rules hold, as ash dieback's; each ash draws then whether it is spared.
    thin: m2 of trunk a ha kept; at each look trees over 15 cm are taken by lot, whatever their kind, until the whole bench is down to it.
    evenly: with thin, the year from which it is held, by taking the same share of every kind and thickness instead."""
    from weald.core.model import RAW
    from weald.processes import rates
    from weald.processes.registry import get
    t0, r = time.time(), make(wood, arm, seed)
    st, names, ha = sow(r, wood, seed), list(r.lib.names), M * M * CELL**2 / 1e4
    live, T = r.model.live(r.params), len(names)

    @jax.jit
    def thick(st):
        h, n, q, _ = r.model._elements(st, live)
        return rates.stem_dbh(h, q)

    @jax.jit
    def leaf(st, area):
        """Leaf overhead as light meets it (ln of light lost), by height; and floor light as it is, without the leaf under 5 m, and without the trees under 5 m."""
        h, n, q, _ = r.model._elements(st, live)
        tau, beer = r.model._tau(st, h, n, q, area), get("light", "layered_beer_lambert").fn
        by = tau @ jax.numpy.asarray(rates.LEAF_SPREAD, tau.dtype)
        return [by[..., a:b].sum(-1).mean() for a, b in LEAF_M] + [beer(tau)[1].mean(), jax.numpy.exp(-by[..., 5:].sum(-1)).mean(), beer(tau.at[..., :5].set(0.0))[1].mean()]
    col = {"landed": "e_seed", "offered": "e_offer", "past_light": "e_light", "let_in": "e_fit", "past_1.3m": "recruits",
           "crown": "ca", "trunk": "ba", "reset": "reset", "felled": "felled", "slow": "slow", "age": "age", "disease": "disease"}
    got = {k: np.zeros((years, T)) for k in (*col, "past_7cm", "past_15cm", "past_30cm", "stems_7cm", "waiting", "young", "young_4.9cm", "grown_15cm")}
    floor, full, leaves = np.zeros(years), 0, np.zeros((years, len(LEAF_M) + 3))
    was_d, was_n = np.asarray(thick(st)), np.asarray(st["n"])
    for y in range(0, years, step):
        if then and y == then[0]:
            r = make(wood, then[1], seed)
            st = r.model.draw_tolerance(st, r.gcell, seed, y)
        st, raw, area = r.run(range(y, y + step), state=st, seed=seed, continuing=thin is not None and y > 0)
        w = slice(y, y + step)
        raw = np.asarray(raw).reshape(step, -1, T, len(RAW))
        for k, c in col.items():
            got[k][w] = raw[..., RAW.index(c)].sum(1) / ha
        floor[w] = raw[:, :, 0, RAW.index("floor")].sum(1) / np.asarray(area).reshape(step, -1).sum(1)
        leaves[w] = np.asarray(leaf(st, jax.numpy.asarray(area)[-1]))
        d, n, tx = np.asarray(thick(st)), np.asarray(st["n"]), np.asarray(st["tx"])
        if thin is not None:
            ba = np.pi / 4e4 * d**2 * n / ha
            lot = np.random.default_rng([15, seed, y]).permutation(np.flatnonzero((n > 0) & (d > 15)))
            over = ba.sum() - thin
            take = lot[:np.searchsorted(np.cumsum(ba.ravel()[lot]), over) + 1] if over > 0 else lot[:0]
            if evenly is not None:
                take = even(n, d, tx, (over if y + step >= evenly else 0) * ha * 4e4 / np.pi, np.random.default_rng([17, seed, y]))
            n = n.copy()
            n.ravel()[take] = 0
            st = st | {"n": jax.numpy.asarray(n)}
        up, up15, up30 = ((n > 0) & (d >= w_) & ~((was_n > 0) & (was_d >= w_)) if y else np.zeros(n.shape, bool) for w_ in (BIG, 15.0, 30.0))
        for k, v in (("past_7cm", n * up / step), ("past_15cm", n * up15 / step), ("past_30cm", n * up30 / step), ("stems_7cm", n * (d >= BIG)), ("young", n * (d < BIG)),
                     ("young_4.9cm", n * (d <= 4.9)), ("grown_15cm", n * (d > 15))):
            got[k][w] = np.bincount(tx.ravel(), weights=v.ravel(), minlength=T)[:T] / ha
        got["waiting"][w] = np.asarray(st["sdl"]).sum(-1).reshape(-1, T).sum(0) / ha
        full = max(full, int((n > 0).sum(-1).max()))
        was_d, was_n = d, n
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{wood}-{name or arm}-{seed}.npz", names=names, floor=floor, full=full, leaves=leaves, **{k.replace(".", "_"): v.astype(np.float32) for k, v in got.items()})
    print(wood, name or arm, seed, f"{years} years, fullest stand {full} of {SLOTS} slots, {time.time() - t0:.0f} s", flush=True)


def load_runs(wood, arm):
    return [np.load(p) for p in sorted(OUT.glob(f"{wood}-{arm}-[0-9].npz"))]


def rate(z, key, k, w):
    return float(z[key.replace(".", "_")][w, list(z["names"]).index(k)].mean()) if k in z["names"] else np.nan


def spread(v, d=1):
    v = np.asarray(v, float)
    return f"{np.nanmean(v):.{d}f} [{np.nanmin(v):.{d}f}, {np.nanmax(v):.{d}f}]" if np.isfinite(v).any() else "-"


def table(woods):
    for wood in woods:
        print(f"\n==== {wood}: mean of seeds [lowest, highest]")
        for arm in ARMS:
            zs = load_runs(wood, arm)
            if not zs:
                continue
            print(f"\n{arm}, {len(zs)} seeds; floor light, years 300-600: {spread([100 * z['floor'][LATE].mean() for z in zs])} %")
            for y in (100, 300, 600):
                w = slice(y - 10, y)
                tot = [z["trunk"][w].mean(0).sum() for z in zs]
                print(f"  year {y}: trunk {spread(tot)} m2/ha; stems over 7 cm a ha, share of trunk %: " + "; ".join(
                    f"{k} {spread([rate(z, 'stems_7cm', k, w) for z in zs], 0)}, {np.mean([100 * rate(z, 'trunk', k, w) / t for z, t in zip(zs, tot)]):.1f}" for k in SHOW))
            print("  a hectare a year, years 100-600     " + "".join(f"{k:>12s}" for k in SHOW))
            w = slice(100, 600)
            for s in STEPS:
                print(f"    {s:33s} " + "".join(f"{np.mean([rate(z, s, k, w) for z in zs]):12.4g}" for k in SHOW))
            for s, d in (("waiting", "seedlings standing"), ("young", "1.3 m to 7 cm, standing"), ("crown", "crown m2 a ha")):
                print(f"    {d:33s} " + "".join(f"{np.mean([rate(z, s, k, w) for z in zs]):12.4g}" for k in SHOW))
            print("  step by step: passed on for each one before (offered is young a m2 of crown a year)")
            chain = [("offered", "crown"), ("past_light", "offered"), ("let_in", "past_light"), ("past_1.3m", "let_in"), ("past_7cm", "past_1.3m")]
            part = {}
            for a, b in chain:
                part[a] = {k: sum(rate(z, a, k, w) for z in zs) / max(sum(rate(z, b, k, w) for z in zs), 1e-30) for k in SHOW}
                print(f"    {a:33s} " + "".join(f"{part[a][k]:12.3g}" for k in SHOW))
            for k in ("ash", "beech"):
                gap = {a: np.log(part[a][k] / part[a]["oak"]) if part[a]["oak"] > 0 and part[a][k] > 0 else np.nan for a in part}
                tot = sum(gap.values())
                print(f"  oak behind {k}, times over: " + ", ".join(f"{a} {np.exp(v):.2g}" for a, v in gap.items()) + f"; all {np.exp(tot):.3g}; share of it by entry's number {100 * gap['offered'] / tot:.0f} %")


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"] and len(sys.argv) in (5, 6, 7):
        run(sys.argv[2], sys.argv[3], int(sys.argv[4]), *map(int, sys.argv[5:]))
    elif sys.argv[1:2] == ["table"]:
        table(sys.argv[2:] or list(WOODS))
    else:
        sys.exit(__doc__)
