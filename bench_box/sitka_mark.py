"""Sitka spruce against its mark (Booklet 48 Fig. 10, unthinned YC 12 at 2.0 m): the candidate's model settings, single
trees on K stands of 900 m2, 2,500 a ha planted at 1.3 m, no entry (est_cap 0) and no wind (the table is unthinned and
unblown), an ordinary upland climate held steady (T_MEAN 8 C, PRECIP 1400 mm; a guess at an upland Yield Class 12 site).
Top height (mean of the 100 tallest a ha), stems and trunk area a ha at 20, 40 and 60 years.
args: seed   env K=20 T_MEAN=8 PRECIP=1400 TRAITS=k=v,... (a sensitivity) HEIGHT_GROWTH=split"""
import json, os, sys
from pathlib import Path
import numpy as np
from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.taxa.library import load

seed = int(sys.argv[1])
K, T_MEAN, PRECIP = int(os.environ.get("K", 20)), float(os.environ.get("T_MEAN", 8.0)), float(os.environ.get("PRECIP", 1400))
cand = json.loads((Path(__file__).parent / "arms/candidate.json").read_text())["model"]
drop = ("ground_layer", "ground_kinds", "ground_fields", "soil_food", "soil_food_lent", "disturbance", "reset_besides_wind", "climate",
        "crown_elm", "crown_hazel_cm2", "leaf_crown", "young_hazel_l0", "young_hazel_seed", "drought_keep")
kw = {k: tuple(tuple(x) if isinstance(x, list) else x for x in v) if isinstance(v, list) else v for k, v in cand.items() if k not in drop}
kw["young_m2"] = (("spruce", 0.19),)  # prior: as pine; no young enter here (est_cap 0)
for flag in ("open_pace", "crowd_diameter", "split_follow"):  # OPEN_PACE=1 CROWD_DIAMETER=1 SPLIT_FOLLOW=1
    if os.environ.get(flag.upper()):
        kw[flag] = True
if os.environ.get("HEIGHT_GROWTH"):  # kg | top_height | split
    kw["height_growth"] = os.environ["HEIGHT_GROWTH"]
g = SyntheticGround.sites([{"t_mean": T_MEAN, "precip": PRECIP}] * K, patches=1, cell_m=30.0)
g.pet_form = "runs"
lib = load("british15+british_more").subset(["spruce"])
if os.environ.get("TRAITS"):  # TRAITS=k=v,k=v: a sensitivity only, never adopted
    import copy
    from weald.taxa.library import Library
    taxa = copy.deepcopy(lib.taxa)
    for kv in os.environ["TRAITS"].split(","):
        k, v = kv.split("=")
        taxa["spruce"][k]["value"] = float(v)
    lib = Library(lib.name, taxa)
r = runner("individuals", g, lib=lib, seed_rain=0.0, est_cap=0.0, disturbance="none", light_even=True,
           dtype="float32", **kw)
m = r.model
st = r.init_state(0)
st, _ = r.plant(st, "spruce", np.full(st["frac"].shape, 2500.0 * 900 / 1e4), 1.3, seed=seed, year=0)
P = m.live(r.params)
ha = K * 900 / 1e4
out, yr = {}, 0
for t in (20, 40, 60):
    st, raw, _ = r.run(range(yr, t), state=st, seed=seed); yr = t
    h, n, pe, _ = m._elements(st, P)
    h, n = np.asarray(h), np.asarray(n)
    d = np.asarray(rates.stem_dbh(h, pe))
    top = []
    for k in range(K):  # the 9 tallest of each 900 m2 stand: 100 a ha
        hk, nk = h.reshape(K, -1)[k], n.reshape(K, -1)[k]
        o = np.argsort(-np.where(nk > 0, hk, -1))
        top.append(hk[o][:9].mean())
    live = n > 0
    out[t] = {"top_h": round(float(np.mean(top)), 1), "stems_ha": round(float(n[live].sum() / ha)), "ba_ha": round(float((n * np.pi * (d / 200) ** 2)[live].sum() / ha), 1),
              "mean_dbh": round(float(np.sqrt((n * d**2)[live].sum() / n[live].sum())), 1)}
mark = {20: (7.3, 2309, 24), 40: (17.2, 1714, 54), 60: (23.7, 1209, 65)}
print(json.dumps({"seed": seed, "K": K, "t_mean": T_MEAN, "precip": PRECIP, "at": out, "mark_top_stems_ba": mark}))
