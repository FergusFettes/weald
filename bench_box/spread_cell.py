"""Spread by cell size (adversary, orch 25 Dec): a bare strip 2 km by 16 km of even ground, the west 2 km planted with
50 grown trees a ha of one kind at year 0; single trees on Britain's entry (counted young, room 0.15, entry outside,
patch 900 m2, slots 768), two_dt dispersal with 12 km support by fft, no outside seed, no disturbance. Front = the
furthest column with at least 1 stem a ha, every 25 years to 100. args: kind cell_m seed"""
import json, sys
import numpy as np
from weald.bench.common import runner
from weald.ground.contract import Grid
from weald.ground.synthetic import SyntheticGround
from weald.taxa.library import load

kind, c, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
YOUNG = {"birch": 0.38, "beech": 0.3}
ny, nx = int(2000 // c), int(16000 // c)
g = SyntheticGround(Grid(ny, nx, c))
r = runner("individuals", g, lib=load("british15").subset([kind]), dtype="float32", dispersal="two_dt", support_m=12000.0,
           disperse_method="fft", seed_rain=0.0, est_light="score", establishment="counted_young", seeds_end="low",
           young_m2=((kind, YOUNG[kind]),), entry_room=0.15, entry_fit="outside", patch_m2=900.0, slots=768, vigour_sd=0.1,
           young_lump=0.1, disturbance="none", disturbance_interval=None)
st = r.init_state()
a = np.zeros(st["frac"].shape)
a[:, : int(2000 // c)] = 50 * min(c * c, 900.0) / 1e4  # 50 a ha on each stand of 900 m2 or the cell
st, _ = r.plant(st, kind, a, 18.0, seed=seed, year=0)
front, yr = {}, 0
for t in (25, 50, 75, 100):
    st, raw, _ = r.run(range(yr, t), state=st, seed=seed); yr = t
    n = np.asarray(st["n"])
    frac = np.asarray(st["frac"])
    stand_m2 = np.minimum(frac * c * c, 900.0)
    per_ha = (n.sum(-1) / np.maximum(stand_m2, 1e-9) * 1e4 * frac).sum(-1)  # stems a ha of cell
    cols = per_ha.mean(0)
    front[t] = round(float((np.flatnonzero(cols >= 1).max() + 1) * c / 1e3), 2)
print(json.dumps({"kind": kind, "cell_m": c, "seed": seed, "front_km": front}), flush=True)
