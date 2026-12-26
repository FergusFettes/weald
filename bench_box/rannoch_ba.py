"""Unthinned trunk area of birch and pine at 100 yr on Rannoch-like ground (orch 3f3510ee), on the 'boxes' preset: 3 x 3 cells of
a hectare, one stand each, edges wrapped; from bare with closed_yearly's outside crop landing each year (pine 77, birch 3,800 a m2);
Rannoch-like synthetic weather 7.0 C, 1,800 mm; wold's Rannoch gusts; DAMS 16 and gyc_share 0.8 for the tree line (a guess, open hill).
ARM: base | cold (5.5 C, 2,200 mm) | poor (Bulletin 124 soil food 1, poor, under soil_food esc) | verypoor (soil food 0) |
crowd (crowd_diameter: Kuehne's diameter brake under crown cover). Reads trunk area, stems past 7 cm, top height, quadratic mean dbh.
args: kind(pine|birch) end(low|high) seed   env ARM READ=40,60,80,100 GUSTS=<npz>"""
import json, os, sys, time
import numpy as np
from weald.bench.common import make, recipe, taxa
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
import jax.numpy as jnp
from weald.run.boxes import REP, boxes

kind, end, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
ARM = os.environ.get("ARM", "base")
READ = tuple(int(x) for x in os.environ.get("READ", "40,60,80,100").split(","))
M = 3
site = {"t_mean": 5.5, "t_amp": 5.8, "precip": 2200.0} if ARM == "cold" else {"t_mean": 7.0, "t_amp": 5.8, "precip": 1800.0}
g = SyntheticGround.sites([site] * M, patches=M, cell_m=100.0)
_gz = np.load(os.environ["GUSTS"])
G50, GUSTS = float(_gz["g50_9"]), _gz[f"gust_9_{seed}"]
CROP = {"pine": 77.0, "birch": 3800.0}
FOOD = {"poor": 1.0, "verypoor": 0.0}


def forcing(years, read=g.forcing):
    f = dict(read(years))
    yy = np.asarray(list(years))
    for k, v in list(f.items()):
        if np.ndim(v) >= 4 and np.shape(v)[3] == len(g.classes):
            f[k] = np.ascontiguousarray(np.asarray(v)[:, :, :, [1]])
    sh = np.shape(f["t_cold"])
    f["site_fraction"] = np.ones(sh + (1,))
    f |= {"gust": np.broadcast_to(GUSTS[yy % len(GUSTS)][:, None, None, None], sh + (1,)).copy(), "gust_50": np.full(sh + (1,), G50),
          "dams": np.full(sh, 16.0), "gyc_share": np.full(sh, 0.8), "seed_in": np.full(sh + (1,), CROP[kind])}
    return f | ({"soil_food": np.full(sh + (1,), FOOD[ARM])} if ARM in FOOD else {})


g2 = type("G", (), {"pet_form": g.pet_form, "grid": g.grid, "classes": (g.classes[1],), "static": g.static,
                    "forcing": staticmethod(forcing), "accept": staticmethod(lambda *a: None)})()
cfg, name = boxes(young_end=end, seedling_end="hill", bog="none", drought_slopes=g.pet_form,
                  changes=dict(leaf_crown=(), drought_keep=()), edges="wrapped", light_even=True, seed_rain=0.0)
cfg |= {"soil_food": "esc"} if ARM in FOOD else {"crowd_diameter": True} if ARM == "crowd" else {}  # the arm: outside the preset on purpose
print(name, "arm", ARM, flush=True)
r = make(recipe(REP), g2, lib=taxa([kind]), **cfg)
m = r.model
st = r.init_state(0)
p = m.live(r.params)
T0, yr, rows = time.time(), 0, {}
for t in READ:
    st, _, _ = r.run(range(yr, t), state=st, seed=seed); yr = t
    h, n, q, _ = m._elements(st, p)
    h = np.asarray(h); n = np.broadcast_to(np.asarray(n), h.shape) * np.asarray(m.speaks(st["frac"]))[..., None]
    d = np.asarray(rates.stem_dbh(jnp.asarray(h), q)) if "d" not in st else np.asarray(st["d"])
    big = (d >= 7) * n
    rows[t] = {"ba_ha": round(float((big * np.pi * (d / 200) ** 2).sum() / (M * M)), 1), "stems7_ha": round(float(big.sum() / (M * M))),
               "stems_ha": round(float(n.sum() / (M * M))), "top_h": round(float(h[n > 0].max()), 1) if (n > 0).any() else 0.0,
               "qmd": round(float(np.sqrt((big * d ** 2).sum() / max(big.sum(), 1e-9))), 1)}
print(json.dumps({"kind": kind, "end": end, "seed": seed, "arm": ARM, "at": rows, "seconds": round(time.time() - T0)}), flush=True)
