"""Growth rule × canopy on individuals at the probes and British closed-forest sites: basal area, the share in trees
>= 80 cm, stems, top height, leader and floor light, last 100 of 400 years.

uv run python tools/canopy/runs.py --out out/canopy/runs.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from weald.bench.common import PROBES, SEED_RAIN, runner
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.run.runner import RAW

DIAM = dict(growth_state="diameter", allometry="light")
F94, F09 = dict(canopy="forclim1994"), dict(canopy="forclim2009")
ARMS = {
    "height x weald": {},
    "height x forclim1994": F94,
    "height x forclim2009": F09,
    "height x pretzsch_l1": dict(canopy="pretzsch_l1"),
    "height x pretzsch_l2": dict(canopy="pretzsch_l2"),
    "diameter x weald": DIAM,
    "diameter x forclim1994": DIAM | F94,
    "diameter x forclim2009": DIAM | F09,
    "diameter x pretzsch_l1": DIAM | dict(canopy="pretzsch_l1"),
    "diameter x pretzsch_l2": DIAM | dict(canopy="pretzsch_l2"),
    "diameter x pretzsch_l2 + size deaths": DIAM | dict(canopy="pretzsch_l2", mortality_size=True),
}
# ForClim's rules into weald, one at a time and all together (growth: weald's diameter state, ForClim's increment)
FC94 = dict(canopy="forclim1994", light_curve="forclim1994", combine="cube_root", growth_state="diameter",
            allometry="light", establishment="forclim1994")
REVERSE = {
    "weald": {},
    "weald + forclim leaf": dict(canopy="forclim1994"),
    "weald + forclim light": dict(light_curve="forclim1994"),
    "weald + forclim combine": dict(combine="cube_root"),
    "weald + forclim growth": DIAM,
    "weald + forclim recruit": dict(establishment="forclim1994"),
    "weald + all forclim": FC94,
}
CLOSED_BA = 20.0  # m2/ha: the stands Huber ch. 3 Fig. 10's measured floor light covers
SITES = {n: PROBES[n] for n in ("mesic", "cold", "dry", "warm", "wet")}
SITES |= {f"Britain {t:g} C {p} mm": {"t_mean": t, "precip": p, "soil_depth": 1.0}
          for t in (8.0, 9.5, 11.0) for p in (550, 600, 700)}


def floor_and_big(run, st):
    m = run.model
    h, n, pe, _ = m._elements(st, m.live(run.params))
    area = st["frac"] * m.cell_area
    tau = m._tau(st, h, n, pe, area)
    w = st["frac"] / jnp.maximum(st["frac"].sum(-1, keepdims=True), 1e-12)
    floor = (jnp.exp(-tau.sum(-1)) * w).sum(-1)  # (site, patch)
    b = n * rates.basal_area(h, pe)
    d = rates.stem_dbh(h, pe)
    big = jnp.where(d >= 80, b, 0.0).sum((-2, -1)) / jnp.maximum(b.sum((-2, -1)), 1e-12)
    ba_ha = b.sum(-1) / jnp.maximum(area, 1e-9) * 1e4  # (site, patch, class)
    closed = np.asarray((ba_ha >= CLOSED_BA) & (st["frac"] > 0)).reshape(len(SITES), -1)
    fc = np.asarray(jnp.exp(-tau.sum(-1))).reshape(len(SITES), -1)
    return (np.asarray(floor).reshape(len(SITES), -1).mean(-1), np.asarray(big).reshape(len(SITES), -1).mean(-1),
            [fc[i][closed[i]] for i in range(len(SITES))])


def closed_pct(x):
    return "" if len(x) == 0 else f"{100 * np.median(x):.1f} ({100 * np.percentile(x, 10):.1f}-{100 * np.percentile(x, 90):.1f})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--years", type=int, default=400)
    ap.add_argument("--patches", type=int, default=8)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--set", choices=("canopy", "reverse"), default="canopy")
    a = ap.parse_args()
    rows = []
    for arm, cfg in (REVERSE if a.set == "reverse" else ARMS).items():
        if a.only and arm not in a.only:
            continue
        g = SyntheticGround.sites(list(SITES.values()), patches=a.patches)
        run = runner("individuals", g, seed_rain=SEED_RAIN, observe="row", **cfg)
        names = run.lib.names
        acc = []
        for seed in a.seeds:
            st, raw, area = run.run(range(a.years), seed=seed)
            last = slice(a.years - 100, a.years)
            ar = area[last][..., None]
            ba = (raw[last][..., RAW.index("ba")] / ar * 1e4).mean(0)  # (site, T)
            stems = (raw[last][..., RAW.index("stems")] / ar * 1e4).sum(-1).mean(0)
            top = raw[last][..., RAW.index("hmax")].max(-1).mean(0)
            fl, big, closed = floor_and_big(run, st)
            acc.append((ba, stems, top, fl, big, closed))
        for i, s in enumerate(SITES):
            ba = np.mean([x[0][i] for x in acc], 0)
            tot = ba.sum()
            rows.append(dict(arm=arm, site=s, ba=round(float(tot), 1),
                             ba_sd=round(float(np.std([x[0][i].sum() for x in acc])), 1),
                             stems=round(float(np.mean([x[1][i] for x in acc]))),
                             top_h=round(float(np.mean([x[2][i] for x in acc])), 1),
                             floor_pct=round(100 * float(np.mean([x[3][i] for x in acc])), 1),
                             floor_closed_pct=closed_pct(np.concatenate([x[5][i] for x in acc])),
                             n_closed=int(sum(len(x[5][i]) for x in acc)),
                             big80=round(float(np.mean([x[4][i] for x in acc])), 3),
                             leader=names[int(ba.argmax())] if tot > 0 else "none",
                             leader_share=round(float(ba.max() / tot), 2) if tot > 0 else 0.0))
            print(rows[-1], flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
