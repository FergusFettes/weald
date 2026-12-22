"""Sensitivity of the diameter rule (main arm, size deaths on) to its new constants, each moved to a value Huber 2019
ch. 3 states as an alternative. Basal area and leader at the mesic and wet probes and two water-limited British
sites, last 100 of 400 years, against the seed spread of the unmoved arm. Nothing is tuned.

- KG_PEAK halved: Huber's G1 roughly doubled the standard kG (p. 136-137).
- SIZE_MORT alpha 2.8: Manusch et al. 2012 for broadleaves (App. S1 p. 186).
- SIZE_MORT factor 1: Manusch's eq. 9, before Huber's 0.1.
- slope A2: kLa -> kLa / 3 + 3 in eq. 4-5 (App. S1 eq. 6-7 p. 184-185).

uv run python tools/diameter_priors.py --out out/diameter/priors.csv
"""

from __future__ import annotations

import argparse
import csv
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from weald.bench.common import PROBES, SEED_RAIN, runner
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.run.runner import RAW

SITES = {"mesic": PROBES["mesic"], "wet": PROBES["wet"],
         "britain 0.5 m": {"t_mean": 9.5, "precip": 600, "soil_depth": 0.5},
         "britain 1 m": {"t_mean": 11.0, "precip": 550, "soil_depth": 1.0}}
ARM = dict(growth_state="diameter", allometry="light", mortality_size=True)
_slope = rates.slope_coefs
VARIANTS = {
    "none": {},
    "KG_PEAK x0.5": {"KG_PEAK": (0.5, 1.0)},
    "SIZE_MORT alpha 2.8": {"SIZE_MORT": (0.1, 2.8)},
    "SIZE_MORT factor 1": {"SIZE_MORT": (1.0, 2.3)},
    "slope A2": {"slope_coefs": lambda kla: _slope(kla / 3 + 3)},
}


@contextmanager
def patched(changes):
    old = {k: getattr(rates, k) for k in changes}
    for k, v in changes.items():
        setattr(rates, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(rates, k, v)


def stats(changes, a):
    with patched(changes):
        g = SyntheticGround.sites(list(SITES.values()), patches=a.patches)
        run = runner("individuals", g, seed_rain=SEED_RAIN, observe="row", **ARM)
        out = []
        for seed in a.seeds:
            _, raw, area = run.run(range(a.years), seed=seed)
            last = slice(a.years - 100, a.years)
            out.append((raw[last][..., RAW.index("ba")] / area[last][..., None] * 1e4).mean(0))  # (site, taxa)
    return np.array(out), run.lib.names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--years", type=int, default=400)
    ap.add_argument("--patches", type=int, default=8)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    a = ap.parse_args()
    base, names = stats({}, a)
    sd = base.sum(-1).std(0)
    rows = []
    for v, ch in VARIANTS.items():
        b = base if v == "none" else stats(ch, a)[0]
        for i, s in enumerate(SITES):
            ba0, ba1 = base[:, i].sum(-1).mean(), b[:, i].sum(-1).mean()
            lead0, lead1 = names[int(base[:, i].mean(0).argmax())], names[int(b[:, i].mean(0).argmax())]
            rows.append(dict(variant=v, site=s, ba=round(float(ba1), 2), d_ba=round(float(ba1 - ba0), 2),
                             seed_sd=round(float(sd[i]), 2), z=round(float((ba1 - ba0) / max(sd[i], 1e-9)), 2),
                             leader=lead1, leader_changed=lead0 != lead1))
            print(rows[-1], flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
