"""The nine Swiss sites of Huber 2019 ch. 3 (Table S5) as a weald ground, and their Table S7 pattern ranges.

Climate: tools/swiss/climate.csv (wold, from MeteoSwiss 1 km normals; 'Source: MeteoSwiss', heights '(c)swisstopo').
Two cases, both to be reported: '1961-1990' as given, and 's5', each month's temperature shifted and rain scaled so
the year matches Table S5. Plant-available water is Table S5's whole-soil bucket, so soil depth = bucket / AWC_PER_M.

Patterns (Table S7 p. 191; Table 3 p. 147): ranges per site for old-growth (no large disturbance) and shifting-mosaic
(1 in 300 years) runs of 1500 years from bare ground. Huber's BA7 and Trs7 count trees of dbh >= 7 cm, TrsPole
8-12 cm, BATrs80 the share of BA7 in trees >= 80 cm, TBA50 the years to reach half of BA7. MinAge50 needs tree age,
which weald does not carry. Basel and Sion already serve as bench targets, and Schaffhausen shares Basel's row:
those three are seen; the other six are the test.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from weald.ground.contract import Grid
from weald.ground.synthetic import SyntheticGround
from weald.processes import water

HERE = Path(__file__).parent
SITES = ("Bever", "Grande Dixence", "Davos", "Adelboden", "Huttwil", "Bern", "Schaffhausen", "Basel", "Sion")
SEEN = {"Basel", "Sion", "Schaffhausen"}
# Table S5: annual mean temperature (C), precipitation (mm), bucket (mm), expected dominant species of PNV
S5 = {
    "Bever": (1.5, 841, 100, "pinus_cembra"),
    "Grande Dixence": (1.2, 1016, 100, "pinus_cembra"),
    "Davos": (3.0, 1007, 100, "picea_abies"),
    "Adelboden": (5.5, 1351, 150, "picea_abies"),
    "Huttwil": (8.1, 1290, 200, "fagus_silvatica"),
    "Bern": (8.4, 1006, 200, "fagus_silvatica"),
    "Schaffhausen": (8.6, 882, 150, "fagus_silvatica"),
    "Basel": (9.2, 784, 150, "fagus_silvatica"),
    "Sion": (9.7, 597, 150, "pinus_silvestris"),
}
# Table S7: pattern -> (old-growth range, shifting-mosaic range)
_ALPINE = dict(BA7=((22, 44), (20, 40)), Trs7=((225, 600), (300, 800)), TrsPole=((50, 300), (50, 300)),
               BATrs80=((0, 0.3), (0, 0.2)), TBA50=((50, 70), (50, 70)))
_LOWLAND = dict(BA7=((33, 55), (30, 50)), Trs7=((150, 600), (200, 800)), TrsPole=((20, 200), (50, 250)),
                BATrs80=((0.075, 0.4), (0.05, 0.3)), TBA50=((30, 50), (30, 50)))
S7 = {
    "Bever": _ALPINE,
    "Grande Dixence": _ALPINE,
    "Davos": dict(BA7=((33, 66), (30, 60)), Trs7=((225, 600), (300, 800)), TrsPole=((20, 200), (50, 250)),
                  BATrs80=((0.05, 0.4), (0.05, 0.3)), TBA50=((50, 70), (50, 70))),
    "Adelboden": dict(BA7=((33, 66), (30, 60)), Trs7=((225, 600), (300, 800)), TrsPole=((20, 200), (50, 250)),
                      BATrs80=((0.075, 0.4), (0.05, 0.3)), TBA50=((40, 60), (40, 60))),
    "Huttwil": dict(BA7=((33, 77), (30, 70)), Trs7=((225, 600), (300, 800)), TrsPole=((20, 200), (50, 250)),
                    BATrs80=((0.075, 0.4), (0.05, 0.3)), TBA50=((40, 60), (40, 60))),
    "Bern": _LOWLAND,
    "Schaffhausen": _LOWLAND,
    "Basel": _LOWLAND,
    "Sion": dict(BA7=((22, 33), (20, 30)), Trs7=((225, 750), (300, 1000)), TrsPole=((100, 300), (150, 400)),
                 BATrs80=((0, 0.01), (0, 0.01)), TBA50=((40, 70), (40, 70))),
}


def climate(case="1961-1990"):
    """{site: (tas (12,), pr (12,), lat)} for case '1961-1990' or 's5'."""
    rows = list(csv.DictReader((HERE / "climate.csv").open()))
    out = {}
    for s in SITES:
        r = sorted((x for x in rows if x["site"] == s and x["period"] == "1961-1990"), key=lambda x: int(x["month"]))
        tas = np.array([float(x["tas_degC"]) for x in r])
        pr = np.array([float(x["pr_mm"]) for x in r])
        if case == "s5":
            t_a, p_a, *_ = S5[s]
            tas, pr = tas + (t_a - tas.mean()), pr * (p_a / pr.sum())
        out[s] = (tas, pr, float(r[0]["lat"]))
    return out


class SwissGround(SyntheticGround):
    """SyntheticGround whose every year is the site's monthly normal: one row per site, one column per patch."""

    @classmethod
    def build(cls, case="1961-1990", patches=16, cell_m=30.0, **kw):
        clim = climate(case)
        n = len(SITES)
        frac = np.zeros((n, patches, 5))
        frac[..., 1] = 1.0
        depth = np.array([S5[s][2] / water.AWC_PER_M for s in SITES])[:, None] * np.ones((1, patches))
        g = cls(Grid(n, patches, cell_m), soil_depth=depth, site_fraction=frac, **kw)
        g.tas_m = np.stack([clim[s][0] for s in SITES])[:, None, :] * np.ones((1, patches, 1))
        g.pr_m = np.stack([clim[s][1] for s in SITES])[:, None, :] * np.ones((1, patches, 1))
        g.lat_m = np.array([clim[s][2] for s in SITES])[:, None] * np.ones((1, patches))
        g.t_mean = g.tas_m.mean(-1)
        g.precip = g.pr_m.sum(-1)
        return g

    def _climate(self, year: int):
        return self.tas_m, self.pr_m, water.thornthwaite(self.tas_m, self.lat_m)


def score(site, pattern, value, regime="shifting-mosaic"):
    """Huber's grading (ch. 3 p. 146): +1 inside the range, -10 at or beyond twice the upper or half the lower bound."""
    lo, hi = S7[site][pattern][0 if regime == "old-growth" else 1]
    if lo <= value <= hi:
        return 1
    if value >= 2 * hi or (lo > 0 and value <= lo / 2):
        return -10
    return 0
