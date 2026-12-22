"""Where the 1971 start loses basal area: native live BA of stems >= 5 cm per open wood as measured, as planted, and after
two years split into growth of the survivors and the deaths, establishment off. Open extract only.

uv run python tools/pinewoods/start.py <open extract dir> <weather.csv> <ground.csv> <out.csv> [--start-dbh cap|keep]"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from weald.bench.common import recipe
from weald.processes import rates
from weald.run.runner import make

from practice import OPEN, YEARS, ground, plant_groups, trees_1971


CLASSES = (5, 10, 20, 30, 40, 50, 60, 200)


def stem_dbh(st, hmax, moist):
    hh, tx = (np.asarray(st[k])[..., moist, :] for k in ("h", "tx"))
    return np.asarray(rates.dbh(hh, hmax[tx])) + (np.asarray(st["d0"])[..., moist, :] if "d0" in st else 0.0)


def ba(st, hmax, moist, cm5=True):
    d, nn = stem_dbh(st, hmax, moist), np.asarray(st["n"])[..., moist, :]
    return np.pi * (d / 200) ** 2 * (nn > 0) * ((d >= 5) if cm5 else 1), nn > 0


def by_size(d0, d1, alive0, alive1, tx, i, years):
    """Per 1971 dbh class of one taxon: stems, survivors' dbh increment (cm/yr), annual death rate."""
    out = []
    for lo, hi in zip(CLASSES[:-1], CLASSES[1:]):
        m = alive0 & (tx == i) & (d0 >= lo) & (d0 < hi)
        sv = m & alive1
        out.append(dict(dbh_class=f"{lo}-{hi}", stems=int(m.sum()),
                        increment_cm_yr=float(((d1 - d0)[sv]).mean() / years) if sv.any() else float("nan"),
                        death_rate_yr=float(1 - (sv.sum() / m.sum()) ** (1 / years)) if m.any() else float("nan")))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("extract", type=Path)
    ap.add_argument("weather")
    ap.add_argument("ground")
    ap.add_argument("out", type=Path)
    ap.add_argument("--start-dbh", default="cap", choices=("cap", "keep"))
    ap.add_argument("--years", type=int, default=2)
    a = ap.parse_args()
    plots = trees_1971(a.extract, "none")
    by_site = {s: sorted(p for t, p in plots if t == s) for s in OPEN}
    P = max(len(v) for v in by_site.values())
    run = make(recipe("individuals"), ground(a.weather, a.ground, P, 150.0), climate="yearly", est_cap=0.0)
    names, hmax = run.lib.names, np.asarray(run.params["h_max"])
    moist = [c.name for c in run.classes].index("moist")
    measured = np.zeros((len(OPEN), P))
    for i, s in enumerate(OPEN):
        for j, p in enumerate(by_site[s]):
            measured[i, j] = sum(np.pi * (d / 200) ** 2 * n for t, d, n in plots[(s, p)] if d >= 5)
    groups, capped = plant_groups(plots, by_site, P, names, hmax, a.start_dbh)
    real = np.zeros((len(OPEN), P), bool)
    for i, s in enumerate(OPEN):
        real[i, : len(by_site[s])] = True
    st = run.init_state(YEARS.start)
    st = st | {"frac": st["frac"] * real[..., None]}
    for (t, h, d), stems in groups.items():
        c = np.zeros(stems.shape + (len(run.classes),))
        c[..., moist] = stems
        st, _ = run.plant(st, t, c, h, d)
    b0, alive0 = ba(st, hmax, moist)
    b0_all, _ = ba(st, hmax, moist, cm5=False)
    st2, _, _ = run.run(range(YEARS.start, YEARS.start + a.years), seed=0, state=st)
    b1, alive1 = ba(st2, hmax, moist)
    surv = alive0 & alive1
    tx = np.asarray(st["tx"])[..., moist, :]
    for t in ("pine", "birch"):
        print(t)
        for r in by_size(stem_dbh(st, hmax, moist), stem_dbh(st2, hmax, moist), alive0, alive1, tx, names.index(t),
                         a.years):
            print("  ", r)
    rows = []
    for i, s in enumerate(OPEN):
        n = len(by_site[s])
        rows.append(dict(site=s, plots=n, measured=measured[i].sum() / n / 0.02, planted=b0[i].sum() / n / 0.02,
                         dead_at_start=(b0_all[i] * (alive0[i] & ~alive1[i])).sum() / n / 0.02,
                         survivors_start=(b0_all[i] * surv[i]).sum() / n / 0.02,
                         survivors_end=(b1[i] * surv[i]).sum() / n / 0.02, end=b1[i].sum() / n / 0.02))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, rows[0].keys())
        wr.writeheader()
        wr.writerows(rows)
    tot = {k: sum(r[k] for r in rows) for k in rows[0] if k not in ("site", "plots")}
    print(f"stems past the cap: {capped}; summed over woods (m2/ha of plot means):",
          {k: round(v, 1) for k, v in tot.items()})


if __name__ == "__main__":
    main()
