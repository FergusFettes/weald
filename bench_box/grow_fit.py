"""Booklet 34 growth fit: a stand started at the table's first row, felled from below to the table's stems at each age; top height and
quadratic girth against the table. args: kind e a k seed -> one json line."""
import csv, json, os, sys, numpy as np, jax.numpy as jnp
from pathlib import Path
from weald.processes import rates
kind, seed = sys.argv[1], int(sys.argv[2])
SETS = [tuple(float(x) for x in t.split(":")) for t in sys.argv[3:]]  # e:a:k, all run in this one process
from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround
from weald.taxa.library import load
TAB = {"oak": ("Oak", "6"), "pine": ("SP", "8"), "birch": ("SAB", "8"), "beech": ("Beech", "6")}
sp, yc = TAB[kind]
T = [x for x in csv.DictReader(open(Path(__file__).resolve().parent.parent / "checks/data/bk34_main_crop.csv")) if x["species"] == sp and x["yield_class"] == yc]
T = {int(x["age"]): (float(x["top_height_m"]), float(x["mean_dbh_cm"]), float(x["stems_per_ha"])) for x in T}
ages = sorted(T)
K = 20
g = SyntheticGround.sites([{}] * K, patches=1)
r = runner("bins", g, lib=load("british15").subset([kind]), seed_rain=0.0, disturbance_interval=None, n_bins=10, bin_move="mean",
           number="whole", growth_budget="light", est_light="score",
           mortality=("background_max_age", "slow_growth_forclim", "growth_table", "cold_dieback", "flood_stress") + (("shade_young",) if os.environ.get("YL") else ()),
           **({"young_light": "counted"} if os.environ.get("YL") else {}))
base = dict(r.params)
m, A = r.model, g.grid.cell_m ** 2
for e, a, k in SETS:
  r.params = {**base, "seed_m2": base["seed_m2"] * 0, "s_e1": base["s_e1"] * k, "gb_scale": jnp.full_like(base["s_e1"], e), "gb_fall": jnp.full_like(base["s_e1"], a)}
  st, _, _ = r.run(range(0, 1), seed=seed)
  h0, d0, n0 = T[ages[0]]
  on = np.asarray(st["frac"]) > 0
  j = int(np.argmin(np.abs(np.log(np.asarray(m.d_bins).ravel()) - np.log(d0))))
  n = np.zeros(np.shape(st["n"])); h = np.asarray(st["h"]).copy(); d = np.asarray(st["d"]).copy()
  n[..., 0, j] = np.where(on, n0 * A / 1e4, 0.0)
  h[..., 0, j] = 0.9 * h0  # mean height of the crop under its top height, assumed
  d[..., 0, j] = d0
  st = {**st, "n": jnp.asarray(n), "h": jnp.asarray(h), "d": jnp.asarray(d)}
  p = m.live(r.params)
  out, err = {}, []
  def stats(st):
      hh, nn, q, _ = m._elements(st, p)
      dd = np.asarray(rates.stem_dbh(hh, q)); hh = np.broadcast_to(np.asarray(hh), dd.shape).ravel(); nn = np.asarray(nn).ravel(); dd = dd.ravel()
      ha = K * A / 1e4
      o = np.argsort(-dd); c = np.cumsum(nn[o]) / ha
      w = np.clip(100 - np.r_[0, c[:-1]], 0, nn[o] / ha); top = (w * hh[o]).sum() / max(w.sum(), 1e-9)
      N = nn.sum() / ha
      dq = np.sqrt((nn * dd ** 2).sum() / max(nn.sum(), 1e-9))
      return top, dq, N
  def fell(st, target):
      nn = np.asarray(st["n"]).copy(); ha = K * A / 1e4
      for c in range(nn.shape[0]):  # per cell, from the smallest class up
          over = nn[c].sum() - target * ha / K
          for b in range(nn.shape[-1]):
              if over <= 0: break
              take = np.minimum(nn[c, ..., b], over * nn[c, ..., b] / max(nn[c, ..., b].sum(), 1e-12))
              took = take.sum(); nn[c, ..., b] -= take; over -= took
      return {**st, "n": jnp.asarray(nn)}
  y = 1
  for age in ages[1:]:
      st, _, _ = r.run(range(y, age - ages[0] + 1), state=st, seed=seed)
      y = age - ages[0] + 1
      top, dq, N = stats(st)
      th, td, tn = T[age]
      out[age] = (round(top, 1), round(dq, 1), round(N))
      err += [np.log(top / th) ** 2, np.log(max(dq, 1e-3) / td) ** 2]
      st = fell(st, tn)
  print(json.dumps({"kind": kind, "e": e, "a": a, "k": k, "seed": seed, "loss": float(np.mean(err)), "at": out,
                    "table": {g_: T[g_] for g_ in ages[1:]}}), flush=True)
