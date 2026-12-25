"""A pure plot planted at a counted spacing and left: every stem starts together at 1.3 m, none comes in after, no gales. So the clock (years a real tree
takes to 1.3 m) and the filling of an opening are both out, and what is left is growth and death in the crowd.
args: kind seed SPACING...   env BINS=10 MOVE=mean TO=40 HEIGHT=kg|top_height|leader FIRST=both|height SCALE= (light use, in place of GB_SCALE) FALL="""
import json, os, sys
import jax.numpy as jnp
import numpy as np
from weald.bench.common import runner
from weald.core.model import fresh
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.taxa.library import load

kind, seed, sp, K, TO = sys.argv[1], int(sys.argv[2]), [int(x) for x in sys.argv[3:]], 10, int(os.environ.get("TO", 40))
g = SyntheticGround.sites([{}] * (K * len(sp)), patches=1); A = g.grid.cell_m ** 2 / 1e4
r = runner("bins", g, lib=load("british15").subset([kind]), seed_rain=0.0, disturbance="none", disturbance_interval=None, n_bins=int(os.environ.get("BINS", 10)),
           bin_move=os.environ.get("MOVE", "mean"), number="whole", growth_budget="light", budget_first=os.environ.get("FIRST", "both"), height_growth=os.environ.get("HEIGHT", "kg"), est_light="score",
           mortality=("background_max_age", "slow_growth_forclim", "growth_table", "cold_dieback", "flood_stress"))
r.params = dict(r.params) | {"seed_m2": r.params["seed_m2"] * 0}
for k, v in (("gb_scale", "SCALE"), ("gb_fall", "FALL")):
    if os.environ.get(v):
        r.params[k] = jnp.full(r.params["h_max"].shape, float(os.environ[v]))
p = r.model.live(r.params); wood = None
st = dict(r.init_state(0))
n0 = np.zeros(st["n"].shape, np.asarray(st["n"]).dtype); C = int(np.asarray(st["frac"]).reshape(-1, st["frac"].shape[-1]).sum(0).argmax())  # the class that has the ground
n0[..., C, 0, 0] = np.repeat(np.round(np.array(sp) * A), K)[:, None]; st["n"] = jnp.asarray(n0)
if "h" in st:
    st["h"] = jnp.where(n0 > 0, rates.H0, st["h"]).astype(st["h"].dtype)
if "d" in st:
    st["d"] = jnp.where(n0 > 0, rates.D_REC, st["d"]).astype(st["d"].dtype)
st["slow"] = fresh(jnp.asarray(n0)).astype(st["slow"].dtype)
for y in range(TO):
    st, _, _ = r.run(range(y, y + 1), state=st, seed=seed)
    h, n, q, _ = r.model._elements(st, p); d = np.asarray(rates.stem_dbh(h, q)); n = np.asarray(n)
    S = lambda x: np.broadcast_to(x, n.shape).reshape(len(sp), K, -1).sum((1, 2)) / (K * A)
    ba, N = S(n * np.pi * (d / 200) ** 2), S(n)
    H, was, wood = S(n * h) / np.maximum(N, 1e-9), wood, S(n * np.pi * (d / 200) ** 2 * h) * rates.GB_FORM
    print(json.dumps(dict(kind=kind, seed=seed, year=y + 1, planted=sp, ba=[round(float(x), 1) for x in ba], stems=[round(float(x)) for x in N],
                          d=[round(float(200 * np.sqrt(b / max(m, 1e-9) / np.pi)), 1) for b, m in zip(ba, N)], h=[round(float(x), 1) for x in H],
                          wood=[round(float(x)) for x in wood], made=None if was is None else [round(float(x), 1) for x in wood - was])), flush=True)
