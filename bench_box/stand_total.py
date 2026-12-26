"""Total trunk area grown (standing + every death at its size when it died), planted, nothing fitted: sitka_mark's stand and
settings for any kind. Against Booklet 34's main crop: lower = standing; upper = standing + each 5-yr stem drop at the main crop's
mean dbh (thinning takes smaller trees, so this over-counts).
args: kind seed planted_ha   env K=12 T_MEAN=8 PRECIP=1400 HEIGHT_GROWTH=split GYC=<share> (exposure_height at that gyc_share)"""
import json, os, sys
from pathlib import Path
import numpy as np
from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.taxa.library import load

kind, seed, planted = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
K = int(os.environ.get("K", 12))
cand = json.loads((Path(__file__).parent / "arms/candidate.json").read_text())["model"]
drop = ("ground_layer", "ground_kinds", "ground_fields", "soil_food", "soil_food_lent", "disturbance", "reset_besides_wind", "climate",
        "crown_elm", "crown_hazel_cm2", "leaf_crown", "young_hazel_l0", "young_hazel_seed", "drought_keep")
kw = {k: tuple(tuple(x) if isinstance(x, list) else x for x in v) if isinstance(v, list) else v for k, v in cand.items() if k not in drop}
kw["young_m2"] = (("spruce", 0.19),) if kind == "spruce" else tuple(x for x in kw["young_m2"] if x[0] == kind)
for k in [k for k, v in kw.items() if isinstance(v, tuple) and v and isinstance(v[0], tuple) and isinstance(v[0][0], str) and k != "young_m2"]:
    kw[k] = tuple(x for x in kw[k] if x[0] == kind)
if os.environ.get("HEIGHT_GROWTH"):  # kg | top_height | split
    kw["height_growth"] = os.environ["HEIGHT_GROWTH"]
for flag in ("open_pace", "crowd_diameter", "split_follow"):  # OPEN_PACE=1 CROWD_DIAMETER=1 SPLIT_FOLLOW=1
    if os.environ.get(flag.upper()):
        kw[flag] = True
if os.environ.get("FIT"):  # the joint fit's numbers (bench_box/fitset.py)
    sys.path.insert(0, str(Path(__file__).parent)); import fitset; kw |= fitset.apply()
g = SyntheticGround.sites([{"t_mean": float(os.environ.get("T_MEAN", 8.0)), "precip": float(os.environ.get("PRECIP", 1400))}] * K, patches=1, cell_m=30.0)
g.pet_form = "runs"
if os.environ.get("GYC"):
    kw["exposure_height"] = True
    _was, _gs = g.forcing, float(os.environ["GYC"])
    def _forcing(years):
        out = _was(years)
        out["gyc_share"] = np.full((len(years), *g.grid.shape), _gs)
        return out
    g.forcing = _forcing
r = runner("individuals", g, lib=load("british15+british_more").subset([kind]), seed_rain=0.0, est_cap=0.0, disturbance="none",
           light_even=True, dtype="float32", **kw)
m = r.model
st = r.init_state(0)
st, _ = r.plant(st, kind, np.full(st["frac"].shape, planted * 900 / 1e4), 1.3, seed=seed, year=0)
P = m.live(r.params)
ha = K * 900 / 1e4
def look(st):
    h, n, pe, _ = m._elements(st, P)
    h, n = np.asarray(h), np.asarray(n)
    return h, n, np.where(n > 0, np.pi * (np.asarray(rates.stem_dbh(h, pe)) / 200) ** 2, 0.0)
h, n, ba = look(st)
dead, out = 0.0, {}
for y in range(60):
    st, _, _ = r.run(range(y, y + 1), state=st, seed=seed)
    h1, n1, ba1 = look(st)
    dead += float((np.maximum(n - n1, 0) * ba).sum())
    h, n, ba = h1, n1, ba1
    t = y + 1
    if t in (20, 40, 60):
        live = n > 0
        top = np.mean([np.sort(np.where(n.reshape(K, -1)[k] > 0, h.reshape(K, -1)[k], -1))[::-1][:9].mean() for k in range(K)])
        sb = float((n * ba)[live].sum())
        out[t] = {"top_h": round(float(top), 1), "stems_ha": round(float(n[live].sum() / ha)), "ba_ha": round(sb / ha, 1),
                  "dead_ba_ha": round(dead / ha, 1), "total_ha": round((sb + dead) / ha, 1)}
print(json.dumps({"kind": kind, "seed": seed, "planted": planted, "at": out}))
