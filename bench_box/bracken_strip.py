"""Bracken on a synthetic Rannoch strip, ground layer only, no trees, no deer: share of stands holding it by height and class.
args: arm (old|new) seed. gdd5 from Rannoch's air (palimpsest's 100 m field: 1386 - 1.122 m)."""
import json, sys
import numpy as np
import jax.numpy as jnp
from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround
from weald.taxa.library import load

arm, seed = sys.argv[1], int(sys.argv[2])
H = [250, 300, 380, 450, 500, 547, 600, 650, 750]
sites = [{"t_mean": 9.0 - 0.006 * h, "precip": 1600, "wetness": w} for h in H for w in (0.0, 0.7, 1.0)]
g = SyntheticGround.sites(sites, patches=24, cell_m=100.0)
sf = np.asarray(g.site_fraction).copy()
sf[2::3] = 0.0; sf[2::3, :, 3] = 1.0  # third column: all peat
g.site_fraction = sf
gdd = np.array([1386.4 - 1.122 * h for h in H for _ in range(3)])
was = g.forcing
def forcing(years):
    f = dict(was(years)); f["gdd5"] = np.broadcast_to(gdd[None, :, None], (len(years), len(gdd), 24)).copy(); return f
g.forcing = forcing
r = runner("bins", g, lib=load("british15").subset(["birch"]), seed_rain=0.0, est_cap=0.0, disturbance="none", ground_layer="simple")
m = r.model
b = m.gl_names.index("bracken")
if arm == "old":
    for k, v in (("warm_hi", 0.0), ("spread_m", 0.0), ("leave_live", 0.0), ("wl_tol", 0.1)):
        m.gl[k] = jnp.asarray(m.gl[k]).at[b].set(v)
st = r.init_state(0)
out = {}
for y0, y1 in ((0, 30), (30, 90), (90, 130)):
    st, _, _ = r.run(range(y0, y1), state=st, seed=seed)
    here = np.asarray(st["gl_here"])[..., b]  # (sites, patches, C)
    frac = np.asarray(st["frac"])
    on = (here * frac).sum(-1) / frac.sum(-1)
    live = np.asarray(st["gl_live"])[..., b]
    out[y1] = {f"{h}m": [round(float(on[3 * i + j].mean()), 2) for j in range(3)] for i, h in enumerate(H)}
print(json.dumps({"arm": arm, "seed": seed, "share_dry_wet70_peat": out}))
