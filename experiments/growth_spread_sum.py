"""Weald's spread of growth beside the build reserves', and the deaths a year, in 100, that each table gives those stems.
args: adult-death-by-growth.csv growth_spread.py's outputs..."""
import csv
import json
import sys
from collections import defaultdict

from weald.processes.rates import GROWTH_DEATH

STEPS = ("under 0.03", "0.03 to 0.1", "0.1 to 0.2", "0.2 to 0.3", "0.3 to 0.5", "over 0.5")
by_size, runs = defaultdict(dict), defaultdict(list)
for r in csv.DictReader(open(sys.argv[1])):
    by_size[r["kind"], r["cm_from"]][r["growth_cm_a_year"]] = int(r["trees"]), float(r["death_pct_a_year"])
for f in sys.argv[2:]:
    r = json.loads(open(f).read())
    runs[r["kind"]].append(r["at"])


def deaths(share, kind, lo):
    sized = [by_size[kind, lo].get(s, (0, None))[1] for s in STEPS]
    own = None if any(x and d is None for x, d in zip(share, sized)) else round(sum(x * (d or 0) for x, d in zip(share, sized)), 2)
    return {"by growth and size": own, "by growth alone (rates.GROWTH_DEATH)": round(sum(x * d for x, d in zip(share, GROWTH_DEATH[kind])), 2)}


for kind, ats in runs.items():
    for size in ("15-30", "30-999"):
        lo = size.split("-")[0]
        cells = by_size[kind, lo]
        n = sum(c[0] for c in cells.values())
        share = [cells.get(s, (0, 0))[0] / n for s in STEPS]
        print(kind, size, "reserves", [round(x, 2) for x in share], deaths(share, kind, lo))
        for year in ats[0]:
            rows = [a[year][size] for a in ats if size in a[year]]
            w = sum(r["stems_ha"] for r in rows)
            if w:
                share = [sum(r["share"][i] * r["stems_ha"] for r in rows) / w for i in range(6)]
                print("   weald", year, [round(x, 2) for x in share], "stems/ha", round(w / len(ats)), deaths(share, kind, lo),
                      "under 0.1 by seed", [round(sum(r["share"][:2]), 2) for r in rows])
