"""Diameter as the state (growth_state="diameter") against the default, individuals to equilibrium.

Sites: the five probes, the nine British closed-forest checks (8/9.5/11 C x 550/600/700 mm, 1 m soil) and a dry British
site (10 C, 550 mm, 1 m). Per arm and site, the last 100 years: basal area, stems, top height, leader, the share of
basal area in trees of at least 60 cm and at a limit (the dbh cap by default; dbh >= 0.9 d_max otherwise), largest
dbh. Then the self-thinning slope per arm (beech, birch; ForClim slow growth).

uv run python tools/diameter_probe.py --out out/diameter/probe.csv [--years 400] [--patches 16] [--seeds 1 2 3]
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from weald.bench.common import PROBES, SEED_RAIN, runner, taxa
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.run.runner import RAW

D = dict(growth_state="diameter")
ARMS = {
    "default": {},
    "main": D | dict(allometry="light"),
    "main+size": D | dict(allometry="light", mortality_size=True),
    "main kla-tp": D | dict(allometry="light", kla_source="treepars2"),
    "main kla-tp+size": D | dict(allometry="light", kla_source="treepars2", mortality_size=True),
    "taxon": D | dict(allometry="taxon"),
    "taxon+size": D | dict(allometry="taxon", mortality_size=True),
    "fixed g1": D | dict(allometry="fixed", kg_rule="g1"),
    "fixed canopy": D | dict(allometry="fixed", kg_rule="canopy"),
}
SITES = {name: PROBES[name] for name in ("mesic", "cold", "dry", "warm", "wet")}
SITES |= {f"Britain {t:g} C {p} mm 1 m": {"t_mean": t, "precip": p, "soil_depth": 1.0}
          for t in (8.0, 9.5, 11.0) for p in (550, 600, 700)}
SITES["dry British 10 C 550 mm 1 m"] = {"t_mean": 10.0, "precip": 550, "soil_depth": 1.0}


def stand_metrics(run, st, p, cfg):
    h, n, pe, _ = run.model._elements(st, p)
    d = np.asarray(rates.stem_dbh(h, pe))
    b = np.asarray(n * rates.basal_area(h, pe))
    if cfg.get("growth_state") == "diameter":
        limit = d >= 0.9 * np.asarray(pe["d_max"])
    else:
        limit = np.asarray((h - rates.H0) / (pe["h_max"] - rates.H0)) >= rates.X_MAX
    alive = np.asarray(n) > 0
    return b, d, limit, alive


def probe(arm, cfg, a):
    g = SyntheticGround.sites(list(SITES.values()), patches=a.patches)
    run = runner("individuals", g, seed_rain=SEED_RAIN, observe="row", **cfg)
    p = run.model.live(run.params)
    rows = []
    acc = {s: [] for s in SITES}
    for seed in a.seeds:
        st, raw, area = run.run(range(a.years), seed=seed)
        last = slice(a.years - 100, a.years)
        ar = area[last][..., None]
        ba = raw[last][..., RAW.index("ba")] / ar * 1e4
        stems = raw[last][..., RAW.index("stems")] / ar * 1e4
        hmax = raw[last][..., RAW.index("hmax")].max(-1)
        b, d, limit, alive = stand_metrics(run, st, p, cfg)
        for i, s in enumerate(SITES):
            bi = b[i]
            acc[s].append(dict(ba=ba[:, i].mean(0), stems=stems[:, i].sum(-1).mean(), top=hmax[:, i].mean(),
                               big=bi[d[i] >= 60].sum() / max(bi.sum(), 1e-12),
                               lim=bi[limit[i]].sum() / max(bi.sum(), 1e-12),
                               dmax=float(d[i][alive[i]].max()) if alive[i].any() else 0.0))
    for s, r in acc.items():
        bat = np.mean([x["ba"] for x in r], 0)
        tot = [x["ba"].sum() for x in r]
        rows.append(dict(arm=arm, site=s, ba=round(float(np.mean(tot)), 2), ba_sd=round(float(np.std(tot)), 2),
                         stems=round(float(np.mean([x["stems"] for x in r])), 0),
                         top_h=round(float(np.mean([x["top"] for x in r])), 1),
                         leader=run.lib.names[int(bat.argmax())] if bat.sum() > 0 else "none",
                         leader_share=round(float(bat.max() / max(bat.sum(), 1e-12)), 2),
                         ba_ge60=round(float(np.mean([x["big"] for x in r])), 3),
                         ba_at_limit=round(float(np.mean([x["lim"] for x in r])), 3),
                         dbh_max=round(float(np.max([x["dmax"] for x in r])), 1)))
    return rows


def thinning(arm, cfg):
    out = []
    for taxon in ("beech", "birch"):
        g = SyntheticGround.sites([{}], patches=16, cell_m=30.0)
        run = runner("individuals", g, lib=taxa([taxon]), disturbance_interval=None, est_cap=0.0, number="whole",
                     observe="domain", mortality=("slow_growth_forclim",), slots=600, **cfg)
        st = run.init_state()
        n0 = 500
        st = st | {"n": st["n"].at[..., 1, :n0].set(1.0), "h": st["h"].at[..., 1, :n0].set(rates.H0)}
        if "d0" in st:
            st = st | {"d0": st["d0"].at[..., 1, :n0].set(run.model._d0_rec)}
        _, raw, area = run.run(range(300), state=st)
        N = raw[:, 0, RAW.index("stems")] / area * 1e4
        ba = raw[:, 0, RAW.index("ba")] / area * 1e4
        dq = 200 * np.sqrt(ba / np.pi / np.maximum(N, 1e-9))
        dN = -np.diff(np.log(np.maximum(N, 1e-9)), prepend=np.log(max(N[0], 1e-9)))
        thin = (dN > 0.005) & (N > 50) & (N < 0.9 * N[0])
        slope = float(np.polyfit(np.log(dq[thin]), np.log(N[thin]), 1)[0]) if thin.sum() >= 5 else float("nan")
        out.append(dict(arm=arm, site=f"self-thinning {taxon}", slope=round(slope, 3), n_points=int(thin.sum())))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--years", type=int, default=400)
    ap.add_argument("--patches", type=int, default=16)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    keys = ["arm", "site", "ba", "ba_sd", "stems", "top_h", "leader", "leader_share", "ba_ge60", "ba_at_limit", "dbh_max",
            "slope", "n_points"]
    with a.out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        for arm in a.arms:
            for row in probe(arm, ARMS[arm], a) + thinning(arm, ARMS[arm]):
                w.writerow(row)
                fh.flush()
                print(row, flush=True)


if __name__ == "__main__":
    main()
