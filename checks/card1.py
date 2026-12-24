"""Shared by card 1: closed planted stands of one taxon on a synthetic site, and Booklet 34's main-crop tables."""

import csv
from collections import defaultdict

import numpy as np

from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.taxa.library import load

# Booklet 34's species to weald's taxa; SAB is one table for sycamore, ash and birch (Table 72)
SPECIES = {"SP": ["pine"], "Oak": ["oak"], "Beech": ["beech"], "SAB": ["birch", "ash"]}
# Two British sites, assumed: a good lowland one and a poor upland one
SITES = {"lowland": {"t_mean": 10.0, "precip": 800.0, "soil_depth": 1.0},
         "upland": {"t_mean": 7.5, "precip": 1200.0, "soil_depth": 0.5}}
PATCHES, CELL, PLANTED = 10, 30.0, 2500.0  # 10 stands of 30 m, 2,500 a hectare, as stand.py


def tables(path):
    """{species: {yield class: (ages, top heights, quadratic mean dbh)}}."""
    t = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(open(path)):
        t[r["species"]][int(r["yield_class"])].append((int(r["age"]), float(r["top_height_m"]), float(r["mean_dbh_cm"])))
    return {s: {yc: tuple(np.array(c) for c in zip(*sorted(rows))) for yc, rows in v.items()} for s, v in t.items()}


def grow(taxon, site, years=150, **cfg):
    """{age: (top height by the 100 thickest a hectare, quadratic mean dbh, stems a hectare)} for ages 1..years."""
    ha = PATCHES * CELL * CELL / 1e4
    g = SyntheticGround.sites([site], patches=PATCHES, cell_m=CELL)
    run = runner("bins", g, lib=load("british15").subset([taxon]), disturbance_interval=None, est_cap=0.0,
                 number="expected", **cfg)
    m = run.model
    p = m.live(run.params)
    st = run.init_state()
    st = st | {"n": st["n"].at[0, :, 1, 0, 0].set(PLANTED * CELL * CELL / 1e4), "h": st["h"].at[0, :, 1, 0, 0].set(rates.H0)}
    if "d" in st:
        st = st | {"d": st["d"].at[0, :, 1, 0, 0].set(rates.D_REC)}
    out = {}
    for y in range(years):
        st, _, _ = run.run(range(y, y + 1), state=st)
        h, n, q, _ = m._elements(st, p)
        d = np.asarray(rates.stem_dbh(h, q))
        h, n, d = (np.broadcast_to(np.asarray(x), d.shape).ravel() for x in (h, n, d))
        k = n > 1e-9
        h, n, d = h[k], n[k], d[k]
        N = n.sum() / ha
        ba = (n * np.pi * (d / 200) ** 2).sum() / ha
        o = np.argsort(-d)
        c = np.cumsum(n[o]) / ha
        w = np.clip(100 - np.concatenate([[0], c[:-1]]), 0, n[o] / ha)
        out[y + 1] = ((w * h[o]).sum() / max(w.sum(), 1e-9), 200 * np.sqrt(ba / max(N, 1e-9) / np.pi), N)
    return out


def class_at(tab, age, value, col=1):
    """Fractional yield class whose table gives value at age (linear between classes, extended past the ends)."""
    ycs = sorted(tab)
    vals = np.array([np.interp(age, tab[yc][0], tab[yc][col]) for yc in ycs])
    return float(np.interp(value, vals, ycs, left=None, right=None)) if vals[0] <= value <= vals[-1] else \
        float(ycs[0] + (value - vals[0]) * (ycs[1] - ycs[0]) / (vals[1] - vals[0])) if value < vals[0] else \
        float(ycs[-1] + (value - vals[-1]) * (ycs[-1] - ycs[-2]) / (vals[-1] - vals[-2]))


def class_curve(tab, yc, ages, col=1):
    """The table's column at ages for a fractional yield class, linear between neighbouring classes."""
    ycs = sorted(tab)
    per = np.array([[np.interp(a, tab[c][0], tab[c][col]) for a in ages] for c in ycs])
    return np.array([np.interp(yc, ycs, per[:, i]) if ycs[0] <= yc <= ycs[-1] else
                     per[0, i] + (yc - ycs[0]) * (per[1, i] - per[0, i]) / (ycs[1] - ycs[0]) if yc < ycs[0] else
                     per[-1, i] + (yc - ycs[-1]) * (per[-1, i] - per[-2, i]) / (ycs[-1] - ycs[-2]) for i in range(len(ages))])
