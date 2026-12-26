"""Shared by card 2: Hülsmann et al.'s reserve plots, and weald grown on each plot's climate with its own taxa."""

import csv
from collections import defaultdict

import numpy as np

from weald.bench.common import SEED_RAIN, runner
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.taxa.library import load

PATCHES, CELL = 10, 30.0
YEARS, READ = 500, range(300, 501, 25)  # grown from bare ground; read once old growth has had 300 years
SHARE = 0.8  # plots scored: at least this share of basal area in taxa weald has


def plots(data, part):
    """Plots of the reserves dealt to part, with SHARE of their basal area in weald's taxa."""
    parts = {r["reserve"]: r["part"] for r in csv.DictReader(open(data.file("odbl/hulsmann2018_parts.csv"), encoding="utf-8"))}
    return [r for r in csv.DictReader(open(data.file("odbl/hulsmann2018_plots.csv"), encoding="utf-8"))
            if parts[r["reserve"]] == part and float(r["weald_share"]) >= SHARE]


def stand(n, d, ha, d0):
    """(stems a hectare from d0, their quadratic mean dbh, share of them under 20 cm)."""
    k = d >= d0
    N = n[k].sum() / ha
    ba = (n[k] * np.pi * (d[k] / 200) ** 2).sum() / ha
    return N, 200 * np.sqrt(ba / max(N, 1e-9) / np.pi), n[k & (d < 20)].sum() / ha / max(N, 1e-9)


def grow(taxa, sites, seed=0):
    """[(stems, dq, share under 20 cm), from 7 cm] per site, averaged over the years READ."""
    g = SyntheticGround.sites(sites, patches=PATCHES, cell_m=CELL)
    run = runner("bins", g, lib=load("british15").subset(list(taxa)), seed_rain=SEED_RAIN)
    m, p = run.model, None
    st, y0, acc = run.init_state(), 0, defaultdict(list)
    for y in READ:
        st, _, _ = run.run(range(y0, y), seed=seed, state=st)
        y0 = y
        p = p or m.live(run.params)
        h, n, q, _ = m._elements(st, p)
        d = np.asarray(rates.stem_dbh(h, q))
        n = np.broadcast_to(np.asarray(n), d.shape)
        for i in range(len(sites)):
            acc[i].append(stand(n[i].ravel(), d[i].ravel(), PATCHES * CELL * CELL / 1e4, 7.0))
    return [tuple(np.mean(acc[i], axis=0)) for i in range(len(sites))]


def path(taxa, sites, seed=0, every=5):
    """Per site, (years, stems, dq, share under 20 cm) from 7 cm, read every few years from bare ground to YEARS."""
    g = SyntheticGround.sites(sites, patches=PATCHES, cell_m=CELL)
    run = runner("bins", g, lib=load("british15").subset(list(taxa)), seed_rain=SEED_RAIN)
    m = run.model
    p = m.live(run.params)
    st, y0, acc = run.init_state(), 0, [[] for _ in sites]
    for y in range(every, YEARS + 1, every):
        st, _, _ = run.run(range(y0, y), seed=seed, state=st)
        y0 = y
        h, n, q, _ = m._elements(st, p)
        d = np.asarray(rates.stem_dbh(h, q))
        n = np.broadcast_to(np.asarray(n), d.shape)
        for i in range(len(sites)):
            acc[i].append((y,) + stand(n[i].ravel(), d[i].ravel(), PATCHES * CELL * CELL / 1e4, 7.0))
    return [np.array(a) for a in acc]


def matched(data, part):
    """Per plot: (plot row, year weald first reaches the plot's Dq, weald's stems there, its share under 20 cm there);
    year None if it never does."""
    by = defaultdict(list)
    for r in plots(data, part):
        by[r["taxa"]].append(r)
    out = []
    for taxa, rs in sorted(by.items()):
        paths = path(taxa.split(";"), [{"t_mean": float(r["t_mean"]), "precip": float(r["precip"])} for r in rs])
        for r, a in zip(rs, paths):
            k = np.nonzero(a[:, 2] >= float(r["dq_cm"]))[0]
            out.append((r, None, None, None) if not len(k) else (r, int(a[k[0], 0]), float(a[k[0], 1]), float(a[k[0], 3])))
    return out


def score(data, part):
    """Per plot: observed and weald's (stems, dq, share under 20 cm), from 7 cm."""
    ps = plots(data, part)
    by = defaultdict(list)
    for r in ps:
        by[r["taxa"]].append(r)
    out = []
    for taxa, rs in sorted(by.items()):
        sim = grow(taxa.split(";"), [{"t_mean": float(r["t_mean"]), "precip": float(r["precip"])} for r in rs])
        out += [(r, s) for r, s in zip(rs, sim)]
    return out
