"""Shared by card 2: Hülsmann et al.'s reserve plots, and weald grown on each plot's climate with its own taxa."""

import csv
from collections import defaultdict

import numpy as np

from weald.bench.common import SEED_RAIN, boxes_runner, runner
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.run.boxes import BOXES
from weald.taxa.library import load

PATCHES, CELL = 10, 30.0
YEARS, READ = 500, range(300, 501, 25)  # grown from bare ground; read once old growth has had 300 years
STANDS = (3, 4)  # boxes: cells of a hectare for each plot, a stand of the preset's patch_m2 in each
WIND = {"dams": 11.0, "share": 1.0, "gust": 36.0}  # GUESS: scripts/picture.py's sheltered lowland, for every reserve
CROP = {"pine": 77.0, "birch": 3800.0, "beech": 145.0, "ash": 430.0, "hazel": 7.0, "lime": 300.0, "elm": 2325.0, "alder": 3800.0}  # seed a m2 a year from outside, scripts/picture.py's; alder's is birch's, a GUESS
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


class Reserve:
    """One plot's ground for the 'boxes' rules: STANDS cells on the plot's climate, and what the preset asks for that the reserve data
    lack. STAND-INS, not measured there: gusts (Gumbel about a 50-year gust), DAMS, share of full height, seed from outside (each of
    the plot's own kinds at its counted crop, as if like wood stood round it), and by the settings below even light and no bog."""

    def __init__(self, site, taxa, seed, wind=None):
        self.g = SyntheticGround.sites([site] * STANDS[0], patches=STANDS[1], cell_m=100.0)
        self.grid, self.static, self.accept, self.pet_form = self.g.grid, self.g.static, self.g.accept, self.g.pet_form
        self.moist = [c.name for c in self.g.classes].index("moist")
        self.classes = (self.g.classes[self.moist],)
        self.taxa, self.seed, self.wind = taxa, seed, WIND | (wind or {})

    def forcing(self, years):
        f, C = dict(self.g.forcing(years)), len(self.g.classes)
        f = {k: np.asarray(v)[:, :, :, [self.moist]] if np.ndim(v) >= 4 and np.shape(v)[3] == C else v for k, v in f.items()}
        cells, g50 = np.shape(f["t_cold"]), self.wind["gust"]
        spread = g50 / 10.9  # as scripts/picture.py
        worst = np.array([g50 - 3.9 * spread + np.random.default_rng([self.seed, 34, y]).gumbel(0.0, spread) for y in years])
        return f | {"site_fraction": np.ones(cells + (1,)), "gust": np.broadcast_to(worst[:, None, None, None], cells + (1,)).copy(),
                    "gust_50": np.full(cells + (1,), g50), "dams": np.full(cells, self.wind["dams"]), "gyc_share": np.full(cells, self.wind["share"]),
                    "seed_in": np.broadcast_to([CROP[k] for k in self.taxa], cells + (len(self.taxa),)).copy()}


def stands(taxa, sites, seed=0, rules="default", young_end=None, seedling_end=None, wind=None, changes=None):
    """Yields (indices of its sites, runner, ha a site) under rules: default (bins) | boxes (single trees, a grid for each site, both ends named)."""
    lib = load("british15").subset(list(taxa))
    if rules == "default":
        if young_end or seedling_end or wind or changes:
            raise ValueError("card 2: ends, wind and changes belong to rules='boxes'")
        yield range(len(sites)), runner("bins", SyntheticGround.sites(sites, patches=PATCHES, cell_m=CELL), lib=lib, seed_rain=SEED_RAIN), PATCHES * CELL * CELL / 1e4
    elif rules == "boxes":
        own = {"leaf_crown": tuple(r for r in BOXES["leaf_crown"] if r[0] in taxa), "drought_keep": tuple(k for k in BOXES["drought_keep"] if k in taxa)}
        for i, site in enumerate(sites):
            g = Reserve(site, list(taxa), seed, wind)
            yield [i], boxes_runner(g, lib=lib, young_end=young_end, seedling_end=seedling_end, bog="none", drought_slopes=g.pet_form, edges="wrapped",
                                    light_even=True, seed_rain=0.0, changes=own | (changes or {})), STANDS[0] * STANDS[1] * BOXES["patch_m2"] / 1e4
    else:
        raise ValueError(f"card 2: rules are default or boxes, not {rules!r}")


def looks(taxa, sites, years, seed=0, **rules):
    """Per site, a row a look: (year, stems, dq, share under 20 cm), from 7 cm, from bare ground; then trunk area of each kind, m2/ha."""
    out, own_grid = [[] for _ in sites], rules.get("rules") == "boxes"  # boxes: all of a grid is one site
    for index, run, ha in stands(taxa, sites, seed, **rules):
        m, p = run.model, None
        st, y0 = run.init_state(), 0
        for y in years:
            st, _, _ = run.run(range(y0, y), seed=seed, state=st)
            y0 = y
            p = p or m.live(run.params)
            h, n, q, _ = m._elements(st, p)
            d = np.asarray(rates.stem_dbh(h, q))
            n = np.broadcast_to(np.asarray(n), d.shape)
            kinds = np.asarray(m._per_taxon(st, (d >= 7.0) * n * np.pi * (d / 200) ** 2)) / ha
            for row, i in enumerate(index):
                k = slice(None) if own_grid else row
                out[i].append((y,) + stand(n[k].ravel(), d[k].ravel(), ha, 7.0) + tuple(kinds[k].reshape(-1, len(taxa)).sum(0)))
    return [np.array(a) for a in out]


def grow(taxa, sites, seed=0, **rules):
    """[(stems, dq, share under 20 cm), from 7 cm] per site, averaged over the years READ."""
    return [tuple(a[:, 1:4].mean(0)) for a in looks(taxa, sites, READ, seed, **rules)]


def path(taxa, sites, seed=0, every=5):
    """Per site, (years, stems, dq, share under 20 cm) from 7 cm, read every few years from bare ground to YEARS."""
    return [a[:, :4] for a in looks(taxa, sites, range(every, YEARS + 1, every), seed)]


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


def score(data, part, seed=0, **rules):
    """Per plot: observed and weald's (stems, dq, share under 20 cm), from 7 cm. rules: as stands() takes them; none named, the default."""
    ps = plots(data, part)
    by = defaultdict(list)
    for r in ps:
        by[r["taxa"]].append(r)
    out = []
    for taxa, rs in sorted(by.items()):
        sim = grow(taxa.split(";"), [{"t_mean": float(r["t_mean"]), "precip": float(r["precip"])} for r in rs], seed, **rules)
        out += [(r, s) for r, s in zip(rs, sim)]
    return out
