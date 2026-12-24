"""1.2 Mean diameter by age. The stands of 1.1; weald's quadratic mean dbh against Booklet 34's main crop at the yield class
weald's stand reaches at 50 years. Booklet 34's stands are thinned at marginal intensity, 70 % of the yield class removed
a year (p. 41), every 5 years (p. 112), and its diameters are the main crop's after thinning; weald's stands are unthinned,
so this is reported, not judged."""

import numpy as np
from card1 import SITES, SPECIES, class_at, class_curve, grow, tables

CHECK = dict(
    id="1.2", mark="reported only: thinned tables against unthinned stands",
    data=["checks/data/bk34_main_crop.csv"],
    licence="figures transcribed from Forestry Commission Booklet 34 (Hamilton & Christie 1971), Tables 58, 70-72 (Crown copyright)",
    kind="look",
    expected="weald's unthinned stands thinner than the thinned main crop: ratio of quadratic mean dbh 0.6-0.9 at 40-80 years",
    levels=["standard"], minutes=1,
)


def run(level, data):
    tab = tables(data.file("bk34_main_crop.csv"))
    ratios, parts = [], {}
    for sp, taxa in SPECIES.items():
        t = tab[sp]
        top_age = min(max(a) for a, _, _ in t.values())
        ages = np.arange(40, min(80, top_age) + 1, 20)
        for taxon in taxa:
            for name, site in SITES.items():
                g = grow(taxon, site, years=int(ages[-1]))
                yc = class_at(t, 50, g[50][0])
                ref = class_curve(t, yc, ages, col=2)
                r = np.array([g[a][1] for a in ages]) / ref
                ratios += list(r)
                parts[f"{taxon}_{name}"] = round(float(np.mean(r)), 2)
    return dict(value=float(np.exp(np.mean(np.log(ratios)))), unit="weald / table, quadratic mean dbh at 40-80 years",
                baseline=1.0, n=len(ratios), passed=None, parts=parts, note="geometric mean ratio; baseline 1 is the table itself")
