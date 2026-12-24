"""1.1 Top height by age. Closed planted stands (2,500 a hectare, own mortality, no recruits) of each Booklet 34 species on
two assumed British sites, top height as the booklet defines it: mean height of the 100 thickest trees a hectare (p. 196).
Level: the yield class weald's stand reaches at age 50 must lie within the booklet's classes for that species. Shape: weald's
top heights at 20-100 years against that class's curve, interpolated between the printed classes."""

import numpy as np
from card1 import SITES, SPECIES, class_at, class_curve, grow, tables

CHECK = dict(
    id="1.1", mark="shape error under 1.5 m, and every species' class at 50 years within the booklet's range on both sites",
    data=["checks/data/bk34_main_crop.csv"],
    licence="figures transcribed from Forestry Commission Booklet 34 (Hamilton & Christie 1971), Tables 58, 70-72 (Crown copyright)",
    kind="open",
    expected="default rules (kg growth): stands grow too fast young, as closed stands at 10 C showed top height at 20 years "
             "1.7-2 times the tables: shape error 3-6 m, pine's and oak's classes above the booklet's top on the lowland site; FAIL. "
             "Already looked at: SP14, Oak 8, Beech 10 and SAB 12 against weald's closed stands, and the top-height option "
             "was fitted to those four (same data twice for that option).",
    levels=["standard"], minutes=1,
)


def run(level, data):
    tab = tables(data.file("bk34_main_crop.csv"))
    errs, base, outside, parts = [], [], [], {}
    for sp, taxa in SPECIES.items():
        t = tab[sp]
        top_age = min(max(a) for a, _, _ in t.values())
        ages = np.arange(20, min(100, top_age) + 1, 10)
        for taxon in taxa:
            for name, site in SITES.items():
                g = grow(taxon, site, years=int(ages[-1]))
                h = np.array([g[a][0] for a in ages])
                yc = class_at(t, 50, g[50][0])
                ref = class_curve(t, yc, ages)
                errs.append(float(np.sqrt(np.mean((h - ref) ** 2))))
                base.append(float(np.sqrt(np.mean((g[50][0] * ages / 50 - ref) ** 2))))
                lo, hi = min(t), max(t)
                outside.append(max(lo - yc, yc - hi, 0.0))
                parts[f"{taxon}_{name}_class50"] = round(yc, 1)
                parts[f"{taxon}_{name}_shape_m"] = round(errs[-1], 2)
    value = float(np.mean(errs))
    parts["classes_outside_range"] = int(sum(o > 0 for o in outside))
    return dict(value=value, unit="m, top height against the class curve", baseline=float(np.mean(base)), n=len(errs),
                passed=bool(value < 1.5 and not any(outside)), parts=parts,
                note="baseline: a straight line through weald's own height at 50 years")
