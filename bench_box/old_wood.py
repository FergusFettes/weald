"""A pure wood from bare ground on single trees with vigour, counted entry and gales: trunks and stems over 8 cm, every ten years.
args: kind seed   env SLOTS=256 VIG=0.1 TO=600 SPT= (seeds a young tree) FALL= (seeds a m2 a year)"""
import json
import os
import sys

import numpy as np
from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.taxa.library import load
sys.path.insert(0, os.environ["WOLD_SRC"])
from wold.engine import storm

kind, seed, K, TO = sys.argv[1], int(sys.argv[2]), 20, int(os.environ.get("TO", 600))
one = load("british15").subset([kind])  # crop and seeds a young tree from weald's own table unless told
FALL = float(os.environ.get("FALL", rates.counted_crop([kind], one.arrays(("seed_m2",))["seed_m2"])[0]))
SPT = float(os.environ.get("SPT", 0)) or float(rates.seeds_per_tree([kind])[0])
print(json.dumps(dict(kind=kind, crop=FALL, seeds_a_tree=SPT)), flush=True)
G50 = float(storm.fifty_year_gust(np.array([585000.0]), np.array([290000.0]), np.array([0.0]))[0])
GUSTS = storm.gust(G50, storm.rarity(seed, TO + 1))
g0 = SyntheticGround.sites([{}] * K, patches=1)
ha = K * g0.grid.cell_m**2 / 1e4


class Ground:
    grid, classes, static = g0.grid, g0.classes, staticmethod(g0.static)

    def accept(self, *a):
        pass

    def forcing(self, years):
        yy = np.asarray(list(years))
        s = (len(yy), *g0.grid.shape)
        return g0.forcing(years) | {"seed_in": np.full((*s, 1), FALL), "gust": np.broadcast_to(GUSTS[yy][:, None, None, None], (*s, 5)).copy(), "gust_50": np.full((*s, 5), G50)}


r = runner("individuals", Ground(), lib=load("british15").subset([kind]), seed_rain=0.0, disturbance="storm", disturbance_interval=None, slots=int(os.environ.get("SLOTS", 256)),
           patch_m2=900.0, vigour_sd=float(os.environ.get("VIG", 0.1)), number="whole", growth_budget="light", light_even=True, est_light="score", establishment="counted_seed", seeds_per_tree=((kind, SPT),),
           mortality=("background_max_age", "slow_growth_forclim", "growth_table", "cold_dieback", "flood_stress"))
r.params = dict(r.params) | {"seed_m2": r.params["seed_m2"] * 0}
p, st, rows = r.model.live(r.params), None, []
for y in range(0, TO, 10):
    st, _, _ = r.run(range(y, y + 10), state=st, seed=seed)
    h, n, q, _ = r.model._elements(st, p)
    d, n = np.asarray(rates.stem_dbh(h, q)), np.asarray(n)
    rows.append((y + 10, float((n * np.pi * (d / 200) ** 2).sum() / ha), float(n[d >= 8].sum() / ha), float(n.sum() / ha)))
    if (y + 10) % 50 == 0:
        print(json.dumps(dict(kind=kind, seed=seed, year=y + 10, ba=round(rows[-1][1], 1), over8=round(rows[-1][2]), all=round(rows[-1][3]))), flush=True)
late = np.array([x for x in rows if x[0] >= 400])
if len(late):
    print(json.dumps(dict(kind=kind, seed=seed, late="years 400 on", ba=round(late[:, 1].mean(), 1), over8=round(late[:, 2].mean()), ba_range=[round(late[:, 1].min(), 1), round(late[:, 1].max(), 1)])))
