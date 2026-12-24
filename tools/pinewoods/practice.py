"""Pinewoods practice run on the open woods (plan-2026-12-22.md): every 1971 plot a 200 m2 patch of individuals,
started from its own native trees, grown 1971-2020 on wold's yearly weather; writes predictions only.

uv run python tools/pinewoods/practice.py <open extract dir> <weather.csv> <ground.csv> <out.csv> [--est-cap 0]
[--small none|q13|all] [--storage 150] [--start-dbh cap|keep]. The 2018-22 tables are never opened here."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from weald.bench.common import preset, recipe
from weald.ground.contract import Grid
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates, water
from weald.run.runner import make

OPEN = (1, 2, 3, 5, 7, 8, 9, 10, 14, 16, 17, 18, 20, 22, 24, 25, 26, 27)
PLOT_M = 200 ** 0.5
YEARS = range(1971, 2021)
SEEDS = (0, 1, 2)
TAXON = {"Betula": "birch", "Pinus sylvestris": "pine", "Pinus sp.": "pine", "Salix": "willow", "Sorbus": "rowan",
         "Alnus": "alder", "Juniperus": "juniper", "Populus tremula": "aspen", "Quercus": "oak", "Fraxinus": "ash",
         "Corylus": "hazel", "Ilex": "holly", "Taxus": "yew", "Ulmus": "elm", "Fagus": "beech"}
NONNATIVE = ("Larix", "Picea", "Pseudotsuga", "Pinus contorta", "Abies", "Tsuga", "Thuja", "Chamaecyparis", "Pinus nigra")


def taxon(sp):
    for k, v in TAXON.items():
        if sp.startswith(k):
            return v
    return None


def site_id(v):
    f = float(v)
    assert f == int(f), v
    s = int(f)
    assert s in OPEN, s
    return s


def trees_1971(d: Path, small: str):
    """{(site, plot): [(taxon, dbh, stems)]}, natives weald holds, live; stems < 5 cm by the small-stem option."""
    out, plots = {}, set()
    with open(d / "PINEWOODS1971_SITE_INFO.csv", newline="", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            if r["Plot_no"].strip() and int(float(r["Plot_no"])) <= 16:
                plots.add((site_id(r["Site_no"]), int(float(r["Plot_no"]))))
    with open(d / "PINEWOODS1971_TREE_DATA.csv", newline="", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            if not r["Plot_no"].strip() or r["Dead"].strip() == "D":
                continue
            k = (site_id(r["Site_no"]), int(float(r["Plot_no"])))
            try:
                dbh = float(r["DBH"])
            except ValueError:
                continue
            sp = r["Species"]
            t = taxon(sp)
            if t is None or sp.startswith(NONNATIVE):
                continue
            stems = 1.0
            if dbh < 5:
                nest = r["Nest"].strip()
                if small == "none" or (small == "q13" and nest not in ("1", "3")):
                    continue
                stems = 2.0 if small == "q13" else 1.0
            out.setdefault(k, []).append((t, dbh, stems))
    return {k: out.get(k, []) for k in sorted(plots)}


def height_of(dbh, h_max):
    """rates.dbh inverted; stems past the cap are put at the capped height."""
    x = 1 - np.exp(-rates.ALLOM_S * max(dbh - 0.5, 0.0) / (h_max - rates.H0))
    return rates.H0 + (h_max - rates.H0) * min(x, rates.X_MAX), x > rates.X_MAX


def plant_groups(plots, by_site, P, names, hmax, start_dbh="cap", slope=None):
    """{(taxon, height, dbh or None): stems (sites, P)}, and the count of stems past the cap. cap: every stem at
    its allometric dbh; keep: stems past the cap keep their measured dbh, to 0.1 cm. slope (m/cm per taxon, for
    growth_state diameter): every stem keeps its dbh, height from the constant-slope curve from (D_REC, H0)."""
    groups, capped = {}, 0
    for i, s in enumerate(OPEN):
        for j, p in enumerate(by_site[s]):
            for t, dbh, n in plots[(s, p)]:
                h, cap = height_of(dbh, hmax[names.index(t)])
                capped += cap
                d = round(dbh, 1) if cap and start_dbh == "keep" else None
                if slope is not None:
                    hm, sl = hmax[names.index(t)], slope[names.index(t)]
                    h = rates.H0 + (hm - rates.H0) * -np.expm1(-sl * max(dbh - rates.D_REC, 0.0) / (hm - rates.H0))
                    d = round(dbh, 1)
                groups.setdefault((t, round(h, 3), d), np.zeros((len(OPEN), P)))[i, j] += n
    return groups, capped


class PlotGround(SyntheticGround):
    weather: dict = None

    def _climate(self, year):
        y = min(max(year, YEARS.start), YEARS.stop - 1)
        return tuple(np.broadcast_to(self.weather[k][y][:, None, :], self.grid.shape + (12,)).copy()
                     for k in ("tas_cell", "pr_cell", "pet_cell"))


def ground(weather_csv, ground_csv, n_plots, storage):
    w = {k: {} for k in ("tas_cell", "pr_cell", "pet_cell")}
    rows = {}
    with open(weather_csv, newline="") as fh:
        for r in csv.DictReader(fh):
            rows[(int(r["site"]), int(r["year"]), int(r["month"]))] = r
    for k in w:
        for y in YEARS:
            w[k][y] = np.array([[float(rows[(s, y, m)][k]) for m in range(1, 13)] for s in OPEN])
    depth, base = {}, {}
    with open(ground_csv, newline="") as fh:
        for r in csv.DictReader(fh):
            s, sh = int(r["site"]), float(r["share"])
            depth.setdefault(s, []).append((sh, float(r["soil_depth_m"])))
            base.setdefault(s, []).append((sh, float(r["base_status"])))
    wm = lambda v: sum(a * b for a, b in v) / sum(a for a, _ in v)
    sd = np.array([wm(depth[s]) for s in OPEN])[:, None] * np.ones((1, n_plots))
    bs = np.array([wm(base[s]) for s in OPEN])[:, None] * np.ones((1, n_plots))
    water.AWC_PER_M = storage
    g = PlotGround(Grid(len(OPEN), n_plots, PLOT_M), soil_depth=sd)
    g.class_overrides = {"base_status": np.repeat(bs[..., None], len(g.classes), -1)}
    g.weather = w
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("extract", type=Path)
    ap.add_argument("weather")
    ap.add_argument("ground")
    ap.add_argument("out", type=Path)
    ap.add_argument("--small", default="q13", choices=("none", "q13", "all"))
    ap.add_argument("--storage", type=float, default=150.0)
    ap.add_argument("--start-dbh", default="cap", choices=("cap", "keep"),
                    help="keep: stems past the dbh cap keep their measured dbh (individuals' d0)")
    ap.add_argument("--est-cap", type=float, default=None, help="0 to stop all establishment (original stems only)")
    a = ap.parse_args()
    plots = trees_1971(a.extract, a.small)
    by_site = {s: sorted(p for t, p in plots if t == s) for s in OPEN}
    P = max(len(v) for v in by_site.values())
    g = ground(a.weather, a.ground, P, a.storage)
    kw = dict(climate="yearly")
    if a.est_cap is not None:
        kw["est_cap"] = a.est_cap
    run = make(recipe("individuals"), g, **(preset("individuals") | kw))  # WEALD_PRESET, as the bench
    names = run.lib.names
    hmax = np.asarray(run.params["h_max"])
    moist = [c.name for c in run.classes].index("moist")
    groups, capped = plant_groups(plots, by_site, P, names, hmax, a.start_dbh)
    real = np.zeros((len(OPEN), P), bool)
    for i, s in enumerate(OPEN):
        real[i, : len(by_site[s])] = True
    rows = []
    for seed in SEEDS:
        st = run.init_state(YEARS.start)
        st = st | {"frac": st["frac"] * real[..., None]}
        for (t, h, d), stems in groups.items():
            c = np.zeros(stems.shape + (len(run.classes),))
            c[..., moist] = stems
            st, _ = run.plant(st, t, c, h, d)
        st, _, _ = run.run(YEARS, seed=seed, state=st)
        hh, nn, tx = (np.asarray(st[k])[..., moist, :] for k in ("h", "n", "tx"))
        d = np.asarray(rates.dbh(hh, hmax[tx])) + (np.asarray(st["d0"])[..., moist, :] if "d0" in st else 0.0)
        big = (nn > 0) & (d >= 5)
        ba = np.pi * (d / 200) ** 2 * big
        for i, s in enumerate(OPEN):
            for j, p in enumerate(by_site[s]):
                pine = (tx[i, j] == names.index("pine")) & big[i, j]
                rows.append(dict(seed=seed, site=s, plot=p, ba_m2ha=ba[i, j].sum() / 0.02, stems_ha=big[i, j].sum() / 0.02,
                                 pine_ba_share=ba[i, j][pine].sum() / max(ba[i, j].sum(), 1e-12)))
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w", newline="") as fh:
            wr = csv.DictWriter(fh, rows[0].keys())
            wr.writeheader()
            wr.writerows(rows)
        print(f"seed {seed} done; stems past the dbh cap at the start: {capped}", flush=True)


if __name__ == "__main__":
    main()
