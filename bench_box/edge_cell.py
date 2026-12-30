"""A ripe pine wood beside open ground (orch 0f0cca80 mark 1): cells of 50 m, two rows wrapped across, 30 columns of wood
(pine planted at 18 m to full crown) then 32 of bare ground; Rannoch-like synthetic weather (7.0 C mean, 1,800 mm), wold's Rannoch
gusts (g50 41.5 m/s) under gales with the boxes storm spread; single trees on 900 m2 patches; palimpsest's today rules; no deer.
Reads stems past 1.3 m a ha in the open at 0-50, 100-150, 300-350 and 1,000-1,050 m from the wood's edge.
args: kind(pine|birch) seed   env ENTRY=today|low|high (today: forclim1994_seeded; low|high: entry by seed, count_once)
READ=10,20,40 GUSTS=<npz> K=pine (the wood's kind)"""
import json, os, sys, time
import numpy as np
import jax.numpy as jnp
from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.run.boxes import BOXES
from weald.taxa.library import load

kind, seed = sys.argv[1], int(sys.argv[2])
ENTRY = os.environ.get("ENTRY", "today")
READ = tuple(int(x) for x in os.environ.get("READ", "10,20,40").split(","))
NY, W, OPEN, CELL = 2, 30, 32, 50.0
g = SyntheticGround.sites([{"t_mean": 7.0, "t_amp": 5.8, "precip": 1800.0}] * NY, patches=W + OPEN, cell_m=CELL)
_gz = np.load(os.environ["GUSTS"])
G50, GUSTS = float(_gz["g50_9"]), _gz[f"gust_9_{seed}"]


def forcing(years, read=g.forcing):
    f = dict(read(years))
    yy = np.asarray(list(years))
    sh = np.shape(f["t_cold"]) + (len(g.classes),)
    return f | {"gust": np.broadcast_to(GUSTS[yy % len(GUSTS)][:, None, None, None], sh).copy(), "gust_50": np.full(sh, G50)}


g2 = type("G", (), {"pet_form": g.pet_form, "grid": g.grid, "classes": g.classes, "static": g.static,
                    "forcing": staticmethod(forcing), "accept": staticmethod(lambda *a: None)})()
TODAY = dict(crowns="crowded", young_light="counted", young_p0=0.05, young_m=10.0, young_k="today",
             mortality=("background_max_age", "slow_growth_forclim", "cold_dieback", "flood_stress", "shade_young"),
             drought_form="line", drought_end="hard", growth_budget="light", light_even=True, drought_slopes=g.pet_form)
ENT = {} if ENTRY == "today" else dict(establishment="counted_young", entry_cap="none", young_end=ENTRY, count_once=True)
r = runner("individuals", g2, lib=load("british15").subset(sorted({kind, "pine"})), patch_m2=900.0, slots=1536, vigour_sd=0.1,
           dispersal="two_dt", support_m=1500.0, edges="wrapped_y", disturbance="storm", storm_rule="gales", storm_spread=BOXES["storm_spread"],
           seed_rain=0.0, **TODAY, **ENT)
m = r.model
st = r.init_state(0)
pe0 = {k: np.asarray(v) for k, v in m.live(r.params).items()}
t = list(r.lib.names).index("pine")
ca = float(rates.crown_area(jnp.asarray(18.0), {a: jnp.asarray(b[t]) for a, b in pe0.items()}))
wood = np.zeros(st["frac"].shape)
wood[:, :W] = 900.0 / ca
wood = wood * (np.asarray(st["frac"]) > 0)
st, _ = r.plant(st, "pine", wood, 18.0, seed=seed, year=0)
p = m.live(r.params)
T0, yr, rows = time.time(), 0, {}
COLS = {"0-50": W, "100-150": W + 2, "300-350": W + 6, "1000-1050": W + 20}
for tt in READ:
    st, _, _ = r.run(range(yr, tt), state=st, seed=seed); yr = tt
    h, n, q, _ = m._elements(st, p)
    h, n = np.asarray(h), np.broadcast_to(np.asarray(n), np.shape(h)) * np.asarray(m.speaks(st["frac"]))[..., None]
    up = (h >= 1.3) * n  # (NY, NX, C, slots)
    tx = np.asarray(st["tx"])
    per = {k: {name: round(float((up * (tx == j))[:, c].sum() / (NY * CELL ** 2) * 1e4)) for name, c in COLS.items()} for j, k in enumerate(r.lib.names)}
    rows[tt] = per
print(json.dumps({"kind": kind, "seed": seed, "entry": ENTRY, "at": rows, "seconds": round(time.time() - T0)}), flush=True)
