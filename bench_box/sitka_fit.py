"""Sitka spruce's one fit (orch, 26 Dec): HEIGHT PACE ONLY, h_max and g1's peak dbh increment together, to Booklet 48 Fig. 10's
top height (unthinned YC 12 at 2.0 m, 20-75 years). sitka_mark's stand and settings; one seed; top height every 5 years.
args: h_max peak seed -> one json line"""
import copy, json, os, sys
from pathlib import Path
import numpy as np
from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.taxa.library import Library, load

h_max, peak, seed = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
K = int(os.environ.get("K", 12))
TOP = {20: 7.3, 25: 10.0, 30: 12.5, 35: 14.9, 40: 17.2, 45: 19.2, 50: 21.0, 55: 22.5, 60: 23.7, 65: 24.8, 70: 25.7, 75: 26.5}
cand = json.loads((Path(__file__).parent / "arms/candidate.json").read_text())["model"]
drop = ("ground_layer", "ground_kinds", "ground_fields", "soil_food", "soil_food_lent", "disturbance", "reset_besides_wind", "climate",
        "crown_elm", "crown_hazel_cm2", "leaf_crown", "young_hazel_l0", "young_hazel_seed", "drought_keep")
kw = {k: tuple(tuple(x) if isinstance(x, list) else x for x in v) if isinstance(v, list) else v for k, v in cand.items() if k not in drop}
kw["young_m2"] = (("spruce", 0.19),)
if os.environ.get("HEIGHT_GROWTH"):  # split: peak is ignored, h_max alone sets the height pace
    kw["height_growth"] = os.environ["HEIGHT_GROWTH"]
lib = load("british15+british_more").subset(["spruce"])
taxa = copy.deepcopy(lib.taxa)
taxa["spruce"]["h_max"]["value"] = h_max
lib = Library(lib.name, taxa)
taxa["spruce"]["kg_peak_obs"] = {"value": peak, "unit": "cm/yr", "src": "fit", "method": "fitted"}
g = SyntheticGround.sites([{"t_mean": float(os.environ.get("T_MEAN", 8.0)), "precip": float(os.environ.get("PRECIP", 1400))}] * K, patches=1, cell_m=30.0)
g.pet_form = "runs"
r = runner("individuals", g, lib=lib, seed_rain=0.0, est_cap=0.0, disturbance="none", light_even=True, dtype="float32", **kw)
m = r.model
st = r.init_state(0)
st, _ = r.plant(st, "spruce", np.full(st["frac"].shape, 2500.0 * 900 / 1e4), 1.3, seed=seed, year=0)
P = m.live(r.params)
out, yr = {}, 0
for t in sorted(TOP):
    st, _, _ = r.run(range(yr, t), state=st, seed=seed); yr = t
    h, n, _, _ = m._elements(st, P)
    h, n = np.asarray(h).reshape(K, -1), np.asarray(n).reshape(K, -1)
    out[t] = round(float(np.mean([np.sort(np.where(n[k] > 0, h[k], -1))[::-1][:9].mean() for k in range(K)])), 2)
rms = float(np.sqrt(np.mean([(out[t] - TOP[t]) ** 2 for t in TOP])))
print(json.dumps({"h_max": h_max, "peak": peak, "seed": seed, "rms": round(rms, 3), "top": out}))
