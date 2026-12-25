"""Death fit on woods left alone: one stand from bare ground, counted entry at sourced middles, to 150 years; basal area and stems
from 7 cm at 100 and 150 against the 25 building reserves (beech, oak) and unthinned pine's 56.5. args: kind d b e a k seed."""
import json, os, sys, numpy as np
if os.environ.get("ENTRY") not in ("today", "seed"):
    sys.exit("die_fit: name the entry, ENTRY=today (forclim1994_seeded) | seed (counted_seed, seed a tree); neither is the candidate's")
from weald.processes import rates
import jax.numpy as jnp
kind, seed = sys.argv[1], int(sys.argv[2])
SETS = [tuple(float(x) for x in t.split(":")) for t in sys.argv[3:]]  # d:b:e:a:k
from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround
from weald.taxa.library import load
COUNTED = {"oak": (13, 200), "pine": (77, 600), "birch": (3800, 900), "beech": (145, 200)}  # beech guessed
MARK = {"oak": (35.0, 532.0), "beech": (39.0, 526.0)}
K = 20
g = SyntheticGround.sites([{}] * K, patches=1)
import os
crop, per = COUNTED[kind]
per = float(os.environ.get("SPT", per))
TODAY = os.environ.get("ENTRY") == "today"  # today's entry (forclim1994_seeded) in place of counted, own crowns' seed kept
RESET = os.environ.get("RESET")  # years between whole-stand clearings by all but wind, beside GALE's storms
GALE = os.environ.get("GALE")  # "x,y" BNG metres: wold's storms of today at that place, on level ground
if GALE:
    sys.path.insert(0, os.path.expanduser("src"))
    from wold.engine import storm
    gx, gy = (float(v) for v in GALE.split(","))
    G50 = float(storm.fifty_year_gust(np.array([gx]), np.array([gy]), np.array([0.0]))[0])
    GUSTS = storm.gust(G50, storm.rarity(int(os.environ.get("GSEED", "1")), 400))
def forcing(years, read=g.forcing):
    f = read(years) | {"seed_in": np.full((len(years), *g.grid.shape, 1), float(crop))}
    if GALE:
        yy = np.asarray(list(years))
        C = np.shape(read(years[:1])["t_month"])[3] if False else 5
        f |= {"gust": np.broadcast_to(GUSTS[yy][:, None, None, None], (len(yy), *g.grid.shape, C)).copy(), "gust_50": np.full((len(yy), *g.grid.shape, C), G50)}
    return f
g2 = type("G", (), {"grid": g.grid, "classes": g.classes, "static": g.static, "forcing": staticmethod(forcing), "accept": staticmethod(lambda *a: None)})()
REP = os.environ.get("REP", "bins")  # individuals: single trees, vigour VIG (0.1)
form = {"slots": 1024, "vigour_sd": float(os.environ.get("VIG", 0.1))} if REP == "individuals" else {"n_bins": 10, "bin_move": "mean"}
r = runner(REP, g2, lib=load("british15").subset([kind]), seed_rain=0.0, disturbance_interval=None, **form,
           number="whole", growth_budget="light", light_even=True, est_light="score",
           **({} if TODAY else {"establishment": "counted_seed", "seeds_per_tree": ((kind, float(per)),)}),
           mortality=("background_max_age", "slow_growth_forclim", "growth_table", "cold_dieback", "flood_stress") + (("shade_young",) if os.environ.get("YL") else ()),
           **({"young_light": "counted"} if os.environ.get("YL") else {}),
           growth_mean=int(os.environ.get("GM", 0)),
           crowns=os.environ.get("CROWNS", "today"),  # crowns counted | crowded: each kind's own counted line  # the table on each tree's (or class's) running mean over GM years
           **({"disturbance": "storm+reset", "reset_besides_wind": float(RESET)} if RESET else {"disturbance": "storm"} if GALE else {}))
base = dict(r.params)
m, A = r.model, g.grid.cell_m ** 2
ha = K * A / 1e4
for d, b, e, a, k in SETS:
  full = lambda v: jnp.full_like(base["s_e1"], v)  # noqa: E731
  r.params = {**base, "seed_m2": base["seed_m2"] * (1 if TODAY else 0), "s_e1": base["s_e1"] * k, "gb_scale": full(e), "gb_fall": full(a), "gd_scale": full(d), "gd_size": full(b)}
  p = m.live(r.params)
  st, y, out = None, 0, {}
  for t in (100, 150):
      st, raw, _ = r.run(range(y, t), state=st, seed=seed); y = t
      from weald.run.runner import RAW
      fel = float(np.asarray(raw)[..., RAW.index('felled')].sum() / ha) if 'felled' in RAW else -1
      hh, nn, q, _ = m._elements(st, p)
      dd = np.asarray(rates.stem_dbh(hh, q)).ravel(); nn = np.broadcast_to(np.asarray(nn), np.shape(rates.stem_dbh(hh, q))).ravel()
      big = dd >= 7
      out[t] = (round(float(nn[big].sum() / ha)), round(float((nn[big] * np.pi * (dd[big] / 200) ** 2).sum() / ha), 1), round(fel))
  N, BA = out[150][:2]
  if kind in MARK:
      loss = np.log(max(BA, 1e-3) / MARK[kind][0]) ** 2 + np.log(max(N, 1) / MARK[kind][1]) ** 2
  elif kind == "pine":
      loss = max(0.0, np.log(max(BA, 1e-3) / 56.5)) ** 2
  else:
      loss = 0.0
  print(json.dumps({"rep": REP, "vig": form.get("vigour_sd", 0.0), "kind": kind, "d": d, "b": b, "e": e, "a": a, "k": k, "seed": seed, "loss": float(loss), "at": out}), flush=True)
