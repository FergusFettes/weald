"""Where a pure wood's trunks come from: basal area a hectare a year coming in, growing and dying, by size, and how hard light's share holds growth.
One kind from bare ground, gales at Breckland as in die_fit, today's entry or counted. args: kind seed   env ENTRY=today|counted SPT=300 BINS=10 MOVE=mean SHORT=1"""
import json, os, sys
import numpy as np
import jax, jax.numpy as jnp
from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.taxa.library import load

kind, seed, K = sys.argv[1], int(sys.argv[2]), 20
CROP = (float(rates.counted_crop([kind], load("british15").subset([kind]).arrays(("seed_m2",))["seed_m2"])[0]), float(rates.seeds_per_tree([kind])[0])); print(json.dumps(dict(crop=CROP[0], seeds_a_tree=CROP[1])), flush=True); TODAY = os.environ.get("ENTRY", "today") == "today"
sys.path.insert(0, os.environ["WOLD_SRC"])
from wold.engine import storm
G50 = float(storm.fifty_year_gust(np.array([585000.]), np.array([290000.]), np.array([0.0]))[0]); GUSTS = storm.gust(G50, storm.rarity(seed, 400))
g0 = SyntheticGround.sites([{}] * K, patches=1); ha = K * g0.grid.cell_m ** 2 / 1e4
class G:
    grid, classes, static = g0.grid, g0.classes, staticmethod(g0.static)
    def accept(self, *a): pass
    def forcing(self, years):
        yy = np.asarray(list(years)); s = (len(yy), *g0.grid.shape)
        return g0.forcing(years) | {"seed_in": np.full((*s, 1), float(CROP[0])), "gust": np.broadcast_to(GUSTS[yy][:, None, None, None], (*s, 5)).copy(), "gust_50": np.full((*s, 5), G50)}
r = runner("bins", G(), lib=load("british15").subset([kind]), seed_rain=0.0, disturbance="storm", disturbance_interval=None, n_bins=int(os.environ.get("BINS", 10)), bin_move=os.environ.get("MOVE", "mean"), sapling_dbh_sd=float(os.environ["SD"]) if os.environ.get("SD") else 0.0, number="whole", growth_budget="light", light_even=True,
           est_light="score", **({} if TODAY else {"establishment": "counted_seed", "seeds_per_tree": ((kind, float(os.environ.get("SPT", CROP[1]))),)}),
           mortality=("background_max_age", "slow_growth_forclim", "growth_table", "cold_dieback", "flood_stress"))
if not TODAY: r.params = dict(r.params) | {"seed_m2": r.params["seed_m2"] * 0}
m = r.model; p = m.live(r.params); EDGE = (0, 7, 15, 25, 40, 60, 999); seen = []
real = m._budget
def spy(state, f, h, n, g, L, pe, floor, area, dd=None):
    s = real(state, f, h, n, g, L, pe, floor, area, dd); seen.append([np.asarray(x) for x in (h, np.broadcast_to(n, h.shape), dd, s, L, rates.stem_dbh(h, pe), floor)]); return s
m._budget = spy
def ba(st):
    h, n, q, _ = m._elements(st, p); d = np.asarray(rates.stem_dbh(h, q)); return float((np.asarray(n) * np.pi * (d / 200) ** 2).sum() / ha), float((np.asarray(n) * (d >= 7)).sum() / ha)
st, at = None, 0
m._budget = real
for t in ((40, 150) if os.environ.get("SHORT") else (20, 40, 60, 80, 100, 150)):
    m._budget = real; st, _, _ = r.run(range(at, t), state=st, seed=seed); at = t + 1; b0, n0 = ba(st); m._budget = spy; seen.clear()
    with jax.disable_jit(): st2, raw, _ = r.run(range(t, t + 1), state=st, seed=seed)
    h, n, dd, s, L, d, floor = seen[-1]; up = n * np.pi / 40000 * ((d + dd * s) ** 2 - d ** 2); free = n * np.pi / 40000 * ((d + dd) ** 2 - d ** 2); b1, _ = ba(st2)
    cls = [(d >= a) & (d < b) for a, b in zip(EDGE, EDGE[1:])]; q = lambda x: [round(float(x[c].sum() / ha), 2) for c in cls]
    from weald.core.model import RAW
    print(json.dumps(dict(kind=kind, entry="today" if TODAY else "counted", bins=r.model.cfg.n_bins, move=r.model.cfg.bin_move, sd=r.model.cfg.sapling_dbh_sd, seed=seed, year=t, ba=round(b0, 1), stems7=round(n0), floor=round(float(floor.mean()), 3), grows=round(float(up.sum() / ha), 2), would_grow=round(float(free.sum() / ha), 2),
                          dies=round(b0 + float(up.sum() / ha) - b1, 2), sizes="<7 7-15 15-25 25-40 40-60 60+", stems=[round(x) for x in q(n)], ba_by=q(n * np.pi * (d / 200) ** 2), grows_by=q(up), light_by=[round(float((n * L)[c].sum() / max(n[c].sum(), 1e-9)), 2) for c in cls], dd_by=[round(float((n * dd * s)[c].sum() / max(n[c].sum(), 1e-9)), 2) for c in cls])), flush=True); st = st2
