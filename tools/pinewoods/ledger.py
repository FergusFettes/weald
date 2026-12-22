"""The pinewoods separating test (weald-pines.md section 3): from the 1971 plots at their measured DBH, 1971-2020 on wold's
yearly weather, with a per-plot ledger of native live BA >= 5 cm: growth of the stems already >= 5 cm, BA of those that
died, and ingrowth (stems reaching 5 cm). Writes per seed and plot, with BA by 2020 DBH class. Open extract only.

uv run python tools/pinewoods/ledger.py <open extract dir> <weather.csv> <ground.csv> <out.csv> [--dbh-growth allometric]
[--est-cap 0] [--seeds 0 1 2]
uv run python tools/pinewoods/ledger.py --compare <open extract dir> <out.csv> [...]: per wood beside the 2018-22 survey."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from weald.bench.common import recipe
from weald.processes import rates
from weald.run.runner import make

from practice import OPEN, YEARS, ground, plant_groups, trees_1971
from score import UNSCORED, plots
from sizes import EDGES, table
from start import stem_dbh

CLS = [f"{a}-{b}" for a, b in zip(EDGES[:-1], EDGES[1:])]


def run_one(a, seed, run, groups, real, moist, hmax, P):
    st = run.init_state(YEARS.start)
    st = st | {"frac": st["frac"] * real[..., None]}
    for (t, h, d), stems in groups.items():
        c = np.zeros(stems.shape + (len(run.classes),))
        c[..., moist] = stems
        st, _ = run.plant(st, t, c, h, d)
    z = np.zeros((len(OPEN), P))
    led = {"growth": z.copy(), "dead": z.copy(), "ingrowth": z.copy()}
    ba = lambda d: np.pi * (d / 200) ** 2  # noqa: E731
    d0, h0 = stem_dbh(st, hmax, moist), np.asarray(st["h"])[..., moist, :]
    a0 = (np.asarray(st["n"])[..., moist, :] > 0) & (d0 >= 5)
    for y in YEARS:
        st, _, _ = run.run(range(y, y + 1), seed=seed, state=st)
        d1, h1 = stem_dbh(st, hmax, moist), np.asarray(st["h"])[..., moist, :]
        alive = np.asarray(st["n"])[..., moist, :] > 0
        same = alive & (h1 >= h0)  # a slot that died and took a recruit this year restarts at H0
        a1 = alive & (d1 >= 5)
        led["dead"] += (ba(d0) * (a0 & ~same)).sum(-1)
        led["growth"] += ((ba(d1) - ba(d0)) * (a0 & same)).sum(-1)
        led["ingrowth"] += (ba(d1) * (a1 & ~(a0 & same))).sum(-1)
        d0, h0, a0 = d1, h1, a1
    tx = np.asarray(st["tx"])[..., moist, :]
    pine = tx == run.lib.names.index("pine")
    return led, ba(d0) * a0, d0, a0, pine


def main_run(a):
    plots_ = trees_1971(a.extract, "none")
    by_site = {s: sorted(p for t, p in plots_ if t == s) for s in OPEN}
    P = max(len(v) for v in by_site.values())
    kw = dict(climate="yearly", dbh_growth=a.dbh_growth)
    if a.growth_state == "diameter":
        kw |= dict(growth_state="diameter", allometry=a.allometry, kla_source=a.kla_source)
    if a.mortality_size:
        kw["mortality_size"] = True
    if a.est_cap is not None:
        kw["est_cap"] = a.est_cap
    if a.preset:
        from weald.bench.common import preset
        kw |= preset("individuals", a.preset)
        a.growth_state, a.allometry = kw.get("growth_state", a.growth_state), kw.get("allometry", a.allometry)
    run = make(recipe("individuals"), ground(a.weather, a.ground, P, 150.0), chunk=1, **kw)
    names, hmax = run.lib.names, np.asarray(run.params["h_max"])
    moist = [c.name for c in run.classes].index("moist")
    slope = None
    if a.growth_state == "diameter":
        tp = "_tp" if a.kla_source == "treepars2" else ""
        slope = np.full(len(names), rates.ALLOM_S) if a.allometry == "fixed" else np.asarray(run.params["s_min" + tp])
    groups, _ = plant_groups(plots_, by_site, P, names, hmax, "keep", slope)
    real = np.zeros((len(OPEN), P), bool)
    for i, s in enumerate(OPEN):
        real[i, : len(by_site[s])] = True
    rows = []
    for seed in a.seeds:
        led, b, d, alive, pine = run_one(a, seed, run, groups, real, moist, hmax, P)
        c = np.searchsorted(EDGES, d, side="right") - 1
        for i, s in enumerate(OPEN):
            for j, p in enumerate(by_site[s]):
                r = dict(seed=seed, site=s, plot=p, ba_m2ha=b[i, j].sum() / 0.02, stems_ha=alive[i, j].sum() / 0.02,
                         **{k: v[i, j] / 0.02 for k, v in led.items()})
                for k, lab in enumerate(CLS):
                    m = alive[i, j] & (c[i, j] == k)
                    r[f"pine_ba_{lab}"] = b[i, j][m & pine[i, j]].sum() / 0.02
                    r[f"other_ba_{lab}"] = b[i, j][m & ~pine[i, j]].sum() / 0.02
                rows.append(r)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w", newline="") as fh:
            wr = csv.DictWriter(fh, rows[0].keys())
            wr.writeheader()
            wr.writerows(rows)
        print(f"seed {seed} done", flush=True)


def compare(extract: Path, files):
    both = plots(extract / "PINEWOODS1971_SITE_INFO.csv", "Site_no", "Plot_no") & \
        plots(extract / "scots_pine_2022_site_info.csv", "SITE_NO_SP", "PLOT_NO")
    obs = {}
    for yr, args in ((1971, ("PINEWOODS1971_TREE_DATA.csv", "Site_no", "Plot_no", "DBH", "Species", "Dead",
                              lambda v: v.strip() == "D")),
                     (2022, ("scots_pine_2022_tree_data.csv", "SITE_NO", "PLOT_NO", "DBH", "SPECIES", "DEAD",
                             lambda v: v.strip().lower() == "yes"))):
        obs[yr] = table(extract / args[0], *args[1:], both)
    n = {s: sum(1 for t, _ in both if t == s) for s in OPEN}
    z = np.zeros((2, len(CLS)))
    o = {yr: {s: (obs[yr].get((s, True), z)[1] + obs[yr].get((s, False), z)[1]) / n[s] for s in OPEN} for yr in obs}
    opine = {yr: {s: obs[yr].get((s, True), z)[1] / n[s] for s in OPEN} for yr in obs}
    for f in files:
        rows = list(csv.DictReader(open(f)))
        print(f"\n{f}")
        print("wood    BA71  BA22  weald | growth  dead  ingrowth | pine >=50 cm: 71  22  weald | err22")
        errs, top = [], []
        for s in OPEN:
            r = [x for x in rows if int(x["site"]) == s and (int(x["site"]), int(x["plot"])) in both]
            if not r:
                continue
            m = lambda k: np.mean([float(x[k]) for x in r])  # noqa: E731
            big = m("pine_ba_50-60") + m("pine_ba_60-1000")
            ob = lambda yr: opine[yr][s][-2:].sum()  # noqa: E731
            e = m("ba_m2ha") - o[2022][s].sum()
            if s not in UNSCORED:
                errs.append(abs(e))
                top.append(big - ob(2022))
            print(f"{s:4d}{'*' if s in UNSCORED else ' '} {o[1971][s].sum():5.1f} {o[2022][s].sum():5.1f} {m('ba_m2ha'):6.1f} | "
                  f"{m('growth'):6.1f} {m('dead'):5.1f} {m('ingrowth'):6.1f}   | {ob(1971):16.1f} {ob(2022):4.1f} {big:5.1f}  | {e:+6.1f}")
        print(f"MAE over {len(errs)} scored woods {np.mean(errs):.2f}; pine >=50 cm, weald minus 2022, mean {np.mean(top):+.2f}")


def main():
    if sys.argv[1] == "--compare":
        compare(Path(sys.argv[2]), sys.argv[3:])
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("extract", type=Path)
    ap.add_argument("weather")
    ap.add_argument("ground")
    ap.add_argument("out", type=Path)
    ap.add_argument("--dbh-growth", default="allometric")
    ap.add_argument("--est-cap", type=float, default=None)
    ap.add_argument("--growth-state", default="height", choices=("height", "diameter"))
    ap.add_argument("--allometry", default="light", choices=("light", "taxon", "fixed"))
    ap.add_argument("--kla-source", default="shade_tol", choices=("shade_tol", "treepars2"))
    ap.add_argument("--mortality-size", action="store_true")
    ap.add_argument("--preset", help="a candidate from weald.bench.common.PRESETS; overrides the growth flags")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    main_run(ap.parse_args())


if __name__ == "__main__":
    main()
