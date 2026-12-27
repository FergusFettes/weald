"""Ash and oak from bare ground on rich soil, by themselves and together: tallest class's height (m), stems of 5 cm and crown share by year.
64 stands of 30 m, seed from outside at a full wood's rate for the kinds named. args: seed"""
import json, sys
import numpy as np
import jax.numpy as jnp
from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.taxa.library import load

seed, K = int(sys.argv[1]), 8
for kinds in (("oak",), ("ash",), ("oak", "ash")):
    lib = load("british15").subset(list(kinds)); T = list(lib.names)
    g = SyntheticGround.sites([{"t_mean": 10.0, "t_amp": 7.0, "precip": 900}] * K, patches=K)
    r = runner("bins", g, lib=lib, seed_rain=1.0, n_bins=10, bin_move="mean", number="whole", growth_budget="light", light_even=True, est_light="score", dispersal="two_dt", edges="wrapped",
               establishment="counted_seed", seeds_per_tree=tuple(x for x in (("ash", 144.0),) if x[0] in T), disturbance="none", disturbance_interval=None,
               mortality=("background_max_age", "slow_growth_forclim", "growth_table", "cold_dieback", "flood_stress"))
    p = dict(r.params); print(json.dumps(dict(crops=dict(zip(T, np.asarray(p["seed_m2"]).tolist())))), flush=True); m = r.model; live = m.live(p); st, at, out = None, 0, {}
    for t in (3, 5, 10, 15, 20, 30, 50, 80):
        st, _, _ = r.run(range(at, t), state=st, seed=seed); at = t
        h, n, q, _ = m._elements(st, live); h, d = np.asarray(h), np.asarray(rates.stem_dbh(h, q)); n = np.broadcast_to(np.asarray(n), d.shape)
        c = np.asarray(m._per_taxon(st, h * 0 + n * rates.crown_area(h, q))); c = c.reshape(-1, len(T)).sum(0); row = {}
        for i, k in enumerate(T):
            N, H, D = (np.moveaxis(x, -2, 0)[i].reshape(-1, x.shape[-1]) for x in (n, h, d)); top = [np.max(np.where(a > 0, b, 0)) for a, b in zip(N, H)]; top = [x for x in top if x > 0]
            row[k] = dict(top_h=round(float(np.mean(top)), 1) if top else 0, stems_ha=round(float((N * (D >= 5)).sum() / (K * K * .09))), share=round(float(c[i] / max(c.sum(), 1e-9)), 2))
        out[t] = row
    print(json.dumps(dict(seed=seed, kinds="+".join(kinds), at=out)), flush=True)
