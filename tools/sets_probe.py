"""Taxon sets side by side at the probes and the British closed-forest sites: total basal area, each taxon's share,
effective number of taxa, and flags for behaviour worth a look. Twins add an exact copy of one taxon, to see whether
a second identical species splits the first's share or adds to it.

uv run python tools/sets_probe.py --out out/sets/sets.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from weald.bench.common import PROBES, SEED_RAIN, runner
from weald.ground.synthetic import SyntheticGround
from weald.run.runner import RAW
from weald.taxa.library import Library, load

SITES = {n: PROBES[n] for n in ("cold", "mesic", "wet", "warm", "dry")}
SITES |= {f"Britain {t:g} C {p} mm": {"t_mean": t, "precip": p, "soil_depth": 1.0}
          for t in (8.0, 9.5, 11.0) for p in (550, 600, 700)}
HER = ["pine", "hazel", "holly", "sycamore", "hornbeam", "cherry", "crab_apple"]


def twin(lib, name):
    return Library(f"{lib.name}+{name}_twin", lib.taxa | {f"{name}_twin": dict(lib.taxa[name])})


def sets():
    b15, more = load("british15"), load("british15+british_more")
    return {
        "british15": (b15, "bins", SEED_RAIN),
        "british15+more": (more, "bins", SEED_RAIN),
        "british15+more individuals": (more, "individuals", SEED_RAIN),
        "her seven": (more.subset(HER), "bins", SEED_RAIN),
        "swiss30": (load(str(Path(__file__).parent / "swiss/swiss30.yaml")), "bins", SEED_RAIN),
        "british15 rain 0.02": (b15, "bins", 0.02),
        "pine twin": (twin(b15, "pine"), "bins", SEED_RAIN),
        "pine twin rain 0.02": (twin(b15, "pine"), "bins", 0.02),
        "ash twin": (twin(b15, "ash"), "bins", SEED_RAIN),
        "ash twin rain 0.02": (twin(b15, "ash"), "bins", 0.02),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--years", type=int, default=400)
    ap.add_argument("--patches", type=int, default=8)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    rows = []
    for set_name, (lib, rep, rain) in sets().items():
        if a.only and set_name not in a.only:
            continue
        g = SyntheticGround.sites(list(SITES.values()), patches=a.patches)
        run = runner(rep, g, lib=lib, seed_rain=rain, observe="row")
        names = run.lib.names
        bas, tops = [], []
        for seed in a.seeds:
            _, raw, area = run.run(range(a.years), seed=seed)
            ba = raw[..., RAW.index("ba")] / area[..., None] * 1e4  # (year, site, T)
            bas.append(ba)
            tops.append(raw[..., RAW.index("hmax")].max(-1))
        ba = np.stack(bas)  # (seed, year, site, T)
        last = ba[:, -100:]
        for i, s in enumerate(SITES):
            tot = last[:, :, i].sum(-1)  # (seed, year)
            share = last[:, :, i].mean((0, 1)) / max(float(tot.mean()), 1e-9)
            order = np.argsort(-share)
            enum = 1.0 / max(float((share**2).sum()), 1e-9)
            half = ba[:, -200:-100, i].sum(-1).mean()
            flags = []
            if tot.mean() > 100:
                flags.append("BA > 100")
            if share.max() > 0.9:
                flags.append(f"{names[order[0]]} > 90%")
            if tot.mean() > 1 and tot.std(1).mean() / tot.mean() > 0.25:
                flags.append("swings > 25% within run")
            if half > 1 and abs(tot.mean() - half) / half > 0.15:
                flags.append("not steady (>15% change, last two centuries)")
            rows.append(dict(set=set_name, site=s, ba=round(float(tot.mean()), 1),
                             seed_sd=round(float(tot.mean(1).std()), 1),
                             top_h=round(float(np.stack(tops)[:, -100:, i].mean()), 1), n_eff=round(enum, 2),
                             shares="; ".join(f"{names[j]} {share[j]:.2f}" for j in order if share[j] >= 0.02),
                             flags="; ".join(flags)))
            print(rows[-1], flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
