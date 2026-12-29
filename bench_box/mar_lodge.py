"""Pine entry on Mar Lodge's moor (original set-up 5c811689, now building). Two glens as 2 x 2 km of 25 m cells, edges wrapped,
one stand a cell, single trees with the patch the whole cell; old coning pines scattered as one tree in a cell, Poisson at 0.28 a ha
so that a fifth of the ground lies within 50 m of one (the set-up: under a fifth of plots); each 18 m tall at 50 cm (old open
pines; a guess). The boxes preset, entry by seed at END, the seedling stage at SEND (hill). 1985 to spring 2015; deer bites from
BITES=<npz> (wights' mar-lodge-pine-bites, RULE liked|height, EARLY 13|21 deer to 1995, its dry ground for both glens) or none. GLEN lui (podsol, 6.0 C, 1,000 mm) | derry
(wet gley: the wet class whole, 5.5 C, 1,100 mm); weather synthetic, a guess near Braemar. Gusts: wold's Rannoch (none at Mar Lodge).
Reads in 2015 pines a ha standing older than three years (seedling classes and trees), within 50 m of a coning pine (its cell and the
twelve round it) and beyond, and the share of 60 m2 plots holding one (Poisson on each cell's density). No ground plants: heather's
hold is not applied (it would cut entry by est over pine's ground ref 0.6).
For building, add a fourth argument for Derry only, either a constant depth in metres below ground
or twelve comma-separated monthly depths (Jan-Dec, repeated each year). Uses boxes thin. Omit to replay
the original class-only forecast. SIDE and SLOTS reduce grid and capacity for small probes.
BED=uniform|quarter|rare, MEAN=1|4 for synthetic pine seedbeds (building only).
SHADOW_M optionally replaces the pine 2Dt scale in metres (building prior).
PINE_LOCAL=scale_m,share sends this share by a shorter 2Dt (building prior).
COUNT=extra|standing|pine_four and DEATH=<share a year> set count_once and seedling_death (building only).
ENTRY_FROM=<year>: no entry before it (building only; Lui's plots stayed all but empty until 2008).
older_*: pines that stood in spring 2012 and live in 2015, from a second run of the last three years without entry. The first
reading (pines_ha_*, the lesser of the 2012 and 2015 counts) keeps the dead of those years once seedlings die.
args: glen end seed [depth]   env GUSTS=<npz> SEND=hill BITES"""
import json, os, sys, time
import numpy as np
from weald.bench.common import make, recipe, taxa
from weald.ground.synthetic import SyntheticGround, pine_seedbed
from weald.processes import rates
from weald.run.boxes import REP, boxes

if len(sys.argv) not in (4, 5) or sys.argv[1] not in ("lui", "derry"):
    raise ValueError("expected lui|derry end seed [Derry depth in m]")
glen, end, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
depth = None
if len(sys.argv) == 5:
    depth = np.broadcast_to([float(v) for v in sys.argv[4].split(",")], (12,))
    if glen != "derry" or not (np.isfinite(depth) & (depth >= 0)).all():
        raise ValueError("depth requires Derry and finite monthly values, none above ground")
SEND = os.environ.get("SEND", "hill")
N, CELL, Y0, Y1 = int(os.environ.get("SIDE", 80)), 25.0, 1985, 2015
site = {"t_mean": 6.0, "t_amp": 6.5, "precip": 1000.0} if glen == "lui" else {"t_mean": 5.5, "t_amp": 6.5, "precip": 1100.0, "wetness": 1.0}
CLS = [1] if glen == "lui" else [2]
g = SyntheticGround.sites([site] * N, patches=N, cell_m=CELL)
_gz = np.load(os.environ["GUSTS"])
G50, GUSTS = float(_gz["g50_9"]), _gz[f"gust_9_{seed}"]
RULE, EARLY = os.environ.get("RULE", "liked"), os.environ.get("EARLY", "13")
_bz = np.load(os.environ["BITES"]) if os.environ.get("BITES") else None  # wights 29bdcf1: (seed, year 1985-2015, ground dry|bog, class)
B = None if _bz is None else {k: np.asarray(_bz[f"{RULE}/{EARLY}/seedling_{k}"][seed - 1, :, 0]) for k in ("bitten", "killed")}  # dry for both glens, as wights advise


bed = os.environ.get("BED")
scale = good = None
if bed is not None:
    mean = float(os.environ["MEAN"])
    # Independent prior maps, fixed across years and arms. Half dry, half
    # short (rare: one eighth short). Separate stream from the cone trees.
    dry, short = np.random.default_rng([seed, 1]).random((2, N, N))
    short_mask = short < {"uniform": 1., "quarter": .5, "rare": .125}[bed]
    dry_mask = dry < (.5 if bed != "uniform" else 1.)
    good = short_mask & dry_mask
    scale = pine_seedbed(short_mask, dry_mask, mean=mean,
                         background=.25)  # prior: poor ground keeps one quarter of ordinary entry
    if scale.max() * max(rates.YOUNG_BY_SEED["pine"]) > rates.CROP_COUNTED["pine"]:
        raise ValueError("more young than seeds on good ground")


FROM = int(os.environ.get("ENTRY_FROM", Y0))  # no entry before this year
shut = False  # no entry: the last three years run again for the pines older than three


def forcing(years, read=g.forcing):
    f = dict(read(years))
    yy = np.asarray(list(years))
    for k, v in list(f.items()):
        if np.ndim(v) >= 4 and np.shape(v)[3] == len(g.classes):
            f[k] = np.ascontiguousarray(np.asarray(v)[:, :, :, CLS])
    sh = np.shape(f["t_cold"])
    f["site_fraction"] = np.ones(sh + (1,))
    f |= {"gust": np.broadcast_to(GUSTS[yy % len(GUSTS)][:, None, None, None], sh + (1,)).copy(), "gust_50": np.full(sh + (1,), G50),
          "dams": np.full(sh, 16.0), "gyc_share": np.full(sh, 0.8)}
    if scale is not None:
        f["est_scale"] = np.broadcast_to(scale[..., None, None], sh + (1, 1)).copy()
    if shut or FROM > Y0:
        f["est_scale"] = np.array(f.get("est_scale", np.ones(sh + (1, 1)))) * (not shut) * (yy + Y0 >= FROM)[(slice(None),) + (None,) * (len(sh) + 1)]
    if depth is not None:
        f["water_depth"] = np.broadcast_to(depth, sh + (1, 12)).copy()
    if B is not None:
        i = np.clip(yy, 0, len(B["bitten"]) - 1)
        for key, src in (("seedling_bitten", "bitten"), ("seedling_killed", "killed")):
            f[key] = np.broadcast_to(B[src][i][:, None, None, None, None, :], sh + (1, 1, B[src].shape[-1])).copy()
    return f


g2 = type("G", (), {"pet_form": g.pet_form, "grid": g.grid, "classes": tuple(g.classes[c] for c in CLS), "static": g.static,
                    "forcing": staticmethod(forcing), "accept": staticmethod(lambda *a: None)})()
changes = dict(leaf_crown=(), drought_keep=(), patch_m2=CELL ** 2)
if "SLOTS" in os.environ:
    changes["slots"] = int(os.environ["SLOTS"])
if "PINE_LOCAL" in os.environ:
    changes["pine_local"] = tuple(map(float, os.environ["PINE_LOCAL"].split(",")))
if "COUNT" in os.environ:
    changes["count_once"] = os.environ["COUNT"]
if "DEATH" in os.environ:
    changes["seedling_death"] = float(os.environ["DEATH"])
cfg, name = boxes(young_end=end, seedling_end=SEND, bog="thin" if depth is not None else "none", drought_slopes=g.pet_form,
                  changes=changes, chunk=3, edges="wrapped", light_even=True, seed_rain=0.0)
print(name, "glen", glen, flush=True)
lib = taxa(["pine"])
if "SHADOW_M" in os.environ:
    shadow = float(os.environ["SHADOW_M"])
    if not np.isfinite(shadow) or shadow <= 0:
        raise ValueError("SHADOW_M must be positive and finite")
    lib.taxa["pine"]["disp_m"].update(value=shadow, method="prior", src="prior")
r = make(recipe(REP), g2, lib=lib, **cfg)
m = r.model
per_seed = float(getattr(m, "_sd_enter", [1.])[0] * rates.YOUNG_BY_SEED["pine"][end == "high"] / rates.CROP_COUNTED["pine"])
if scale is not None and scale.max() * per_seed > 1:
    raise ValueError("more seedlings than seeds on good ground after restoring deaths")
rng = np.random.default_rng(1000 + seed)
cone = rng.random((N, N)) < 1 - np.exp(-0.28 * CELL ** 2 / 1e4)
st = r.init_state(0)
st, _ = r.plant(st, "pine", cone.astype(float)[..., None] * (np.asarray(st["frac"]) > 0), 18.0, dbh=50.0, seed=seed, year=0)
T0 = time.time()
p = m.live(r.params)


def standing(st):
    h, n, q, _ = m._elements(st, p)
    h = np.asarray(h); n = np.broadcast_to(np.asarray(n), h.shape) * np.asarray(m.speaks(st["frac"]))[..., None]
    trees = ((h > 0) * n).sum((-1, -2)) - cone  # young trees past 1.3 m, the coning pines left out
    return (trees + np.asarray(st["sdl"]).sum((-1, -2, -3))) / CELL ** 2 * 1e4  # a ha, seedlings in every class and young trees


st, _, _ = r.run(range(0, Y1 - 3 - Y0), state=st, seed=seed)
was, then = standing(st), st
st, _, _ = r.run(range(Y1 - 3 - Y0, Y1 - Y0), state=st, seed=seed)
young = np.minimum(was, standing(st))  # older than three years in 2015: standing in 2012 and still (deaths only take away)
shut = True
old, _, _ = r.run(range(Y1 - 3 - Y0, Y1 - Y0), state=then, seed=seed)
older = standing(old)
over60 = float((np.asarray(old["sdl"])[..., 6:].sum() / CELL ** 2 * 1e4 + older.sum() - np.asarray(old["sdl"]).sum() / CELL ** 2 * 1e4) / older.sum())
yy, xx = np.mgrid[-2:3, -2:3]
near = np.zeros((N, N), bool)
for dy, dx in zip(yy.ravel(), xx.ravel()):
    if (dy * dy + dx * dx) * CELL ** 2 <= 50.0 ** 2:  # cell centres within 50 m
        near |= np.roll(np.roll(cone, dy, 0), dx, 1)
plot = lambda dens: float((1 - np.exp(-dens * 60 / 1e4)).mean())  # noqa: E731
h, n, pe, _ = m._elements(st, p)
live = np.asarray(n) * (np.asarray(h) > 0) * np.asarray(m.speaks(st["frac"]))[..., None]
area = np.pi * (np.asarray(rates.stem_dbh(h, pe)) / 200) ** 2
per_ha = 1e4 / (CELL * N) ** 2
extra = {} if scale is None else dict(bed=bed, mean_scale=mean, peak_scale=float(scale.max()),
                                      good_share=float(good.mean()))
print(json.dumps({**extra, "pine_local": cfg.get("pine_local"), "count_once": cfg["count_once"], "seedling_death": cfg.get("seedling_death"),
                  "seedlings_a_seed": per_seed,
                  "older_near": round(float(older[near].mean()), 1), "older_beyond": round(float(older[~near].mean()), 1),
                  "older_plots_near": round(plot(older[near]), 3), "older_plots_beyond": round(plot(older[~near]), 3),
                  "older_over_60cm": round(over60, 3), "entry_from": FROM, "shadow_m": float(lib.value("disp_m")[0]), "water_depth_m": None if depth is None else depth.tolist(), "side": N,
                  "slots": cfg["slots"], "max_trees_final": int(live.sum(-1).max()),
                  "all_stems_ha": float((live.sum() + np.asarray(st["sdl"]).sum()) * per_ha),
                  "basal_m2_ha": float((live * area).sum() * per_ha),
                  "glen": glen, "end": end, "seed": seed, "send": SEND, "bites": f"{RULE}/{EARLY}" if B is not None else "none", "coning_ha": round(float(cone.mean() * 1e4 / CELL ** 2), 2),
                  "near_share": round(float(near.mean()), 3), "pines_ha_near": round(float(young[near].mean()), 1), "pines_ha_beyond": round(float(young[~near].mean()), 1),
                  "plots_with_pine_near": round(plot(young[near]), 3), "plots_with_pine_beyond": round(plot(young[~near]), 3),
                  "pines_ha_all": round(float(young.mean()), 1), "plots_with_pine_all": round(plot(young), 3), "seconds": round(time.time() - T0)}), flush=True)
