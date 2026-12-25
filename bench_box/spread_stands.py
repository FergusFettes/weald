"""Spread by stands a cell (orch 25 Dec, after spread_cell): a bare strip 2 km by 30 km of even ground, the west 2 km
planted with 50 grown trees a ha of one kind; Britain's entry (counted young, room 0.15, entry outside, patch 900 m2,
slots 768), two_dt with 12 km support by fft, no outside seed, no disturbance. Cells of 100 m with one stand, or of
1 km with k stands of 900 m2 (k copies of one class, each 1/k of the cell). Front = furthest column at 1 stem a ha or more,
every 25 years to 100. due / placed: young a year expected before the draw / placed in the stands, over the whole ground,
in the band 2 to 10 km ahead of the planted edge. args: kind cell_m stands seed"""
import json, os, sys
from dataclasses import replace
import numpy as np
from weald.bench.common import runner
from weald.core.model import RAW
from weald.ground.contract import DEFAULT_CLASSES, Grid
from weald.ground.synthetic import SyntheticGround
from weald.taxa.library import load

kind, c, k, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
LUMP = float(os.environ.get("LUMP", 0.1))  # young_lump: the least share of a tree a young one enters as
YOUNG = {"birch": 0.38, "beech": 0.3, "hazel": 0.11, "oak": 0.065}
EDGE, LONG = 2000.0, 30000.0
ny, nx = int(2000 // c), int(LONG // c)
moist = next(x for x in DEFAULT_CLASSES if x.name == "moist")
g = SyntheticGround(Grid(ny, nx, c), classes=(moist,) * k, site_fraction=np.full((ny, nx, k), 1.0 / k))
r = runner("individuals", g, lib=load("british15").subset([kind]), dtype="float32", dispersal="two_dt", support_m=12000.0,
           disperse_method="fft", seed_rain=0.0, est_light="score", establishment="counted_young", seeds_end="low",
           young_m2=((kind, YOUNG[kind]),), entry_room=0.15, entry_fit="outside", patch_m2=900.0, slots=768, vigour_sd=0.1,
           young_lump=LUMP, disturbance="none", disturbance_interval=None, observe_due=True)
st = r.init_state()
a = np.zeros(st["frac"].shape)
a[:, : int(EDGE // c)] = 50 * min(c * c / k, 900.0) / 1e4  # 50 a ha on each stand
st, _ = r.plant(st, kind, a, 18.0, seed=seed, year=0)
x_km = (np.arange(nx) + 0.5) * c / 1e3
band = (x_km > EDGE / 1e3 + 2) & (x_km < EDGE / 1e3 + 10)
front, due, placed, places, yr = {}, {}, {}, {}, 0
for t in (25, 50, 75, 100):
    st, raw, _ = r.run(range(yr, t), state=st, seed=seed)
    raw = np.asarray(raw)  # (years, ny, nx, C, T, RAW) for stand obs
    col = lambda name: raw[..., RAW.index(name)].sum(axis=tuple(i for i in range(1, raw.ndim - 1) if i != 2))  # (years, nx)
    due[t] = round(float(col("due")[:, band].sum() / (t - yr)), 3)
    placed[t] = round(float(col("recruits")[:, band].sum() / (t - yr)), 3)
    yr = t
    n, frac = np.asarray(st["n"]), np.asarray(st["frac"])
    stand_m2 = np.minimum(frac * c * c, 900.0)
    per_ha = (n.sum(-1) / np.maximum(stand_m2, 1e-9) * 1e4 * frac).sum(-1)  # stems a ha of cell
    cols = per_ha.mean(0)
    on = np.flatnonzero(cols >= 1)
    front[t] = round(float((on.max() + 1) * c / 1e3), 2) if on.size else 0.0
    used = (n > 0).sum(-1)  # places taken a stand, of the slots
    places[t] = [round(float(used.mean()), 1), int(used.max())]
print(json.dumps({"kind": kind, "cell_m": c, "stands": k, "seed": seed, "front_km": front, "due_a_yr_2_10km": due,
                  "placed_a_yr_2_10km": placed, "end_km": LONG / 1e3, "young_lump": LUMP, "places_mean_max": places}), flush=True)
