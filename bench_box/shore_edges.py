"""Seed's entry dates by the coast each edge faces: the date by which the earliest quarter of sound continental cores have
the tree at Lisitsyna 2011's 'stands in the region' share (librarian trees-on-the-shore-1.md, its rule, its tests and its cores, shore-dates-2.csv);
early and late files take the earliest tenth and the middle. An edge with under 4 cores keeps today's date. Run: uv run python -I shore_edges.py <shore-dates-2.csv> <edges.json> <out dir>"""
import csv
import json
import sys

SHARE = {"hazel": 1, "oak": 1.5, "elm": 0.5, "lime": 0.5, "ash": 0.5, "alder": 2.5, "beech": 1, "birch": 5, "pine": 10}
BEFORE = {"birch": 12700.0, "pine": 12700.0}  # there before 12,700 on both shores (the note); the rule looks only after 12,000
MIN_CORES = 4  # the note's bold rows; fewer is a guide only
QUANT = {"": 0.25, "_early": 0.10, "_late": 0.50}


def q(v, p):
    v = sorted(v, reverse=True)
    i = (len(v) - 1) * p
    a = int(i)
    return v[a] + (v[min(a + 1, len(v) - 1)] - v[a]) * (i - a)


rows, base, out = list(csv.DictReader(open(sys.argv[1]))), json.load(open(sys.argv[2])), sys.argv[3]
dates, best = {t: ([], []) for t in SHARE}, {}
for r in rows:  # the librarian's passes_and_early_start already holds the rule's tests; one date a place, its earliest
    t = r["tree"]
    if t in SHARE and float(r["share_pct"]) == SHARE[t] and r["passes_and_early_start"] == "1":
        k = (t, r["shore"], r["site"])
        best[k] = max(best.get(k, 0.0), float(r["first_bp"]))
for (t, shore, _), a in best.items():
    dates[t][0 if shore == "south" else 1].append(a)
for tag, p in QUANT.items():
    e = dict(base)
    se, said = [list(x) for x in base["south_east_bp"]], {}
    for i, t in enumerate(base["taxa"]):
        for c in (0, 1):
            v = dates.get(t, ([], []))[c]
            if t in BEFORE:
                se[i][c], said[f"{t} {'south east'.split()[c]}"] = BEFORE[t], "before 12,700"
            elif len(v) >= MIN_CORES:
                se[i][c] = round(q(v, p), 1)
                said[f"{t} {'south east'.split()[c]}"] = f"{len(v)} cores"
            elif v:
                said[f"{t} {'south east'.split()[c]}"] = f"{len(v)} cores, under {MIN_CORES}: today's date kept"
            else:
                said[f"{t} {'south east'.split()[c]}"] = "no find: today's date kept"
    e |= {"south_east_bp": se, "quantile": p, "thresholds": "lisitsyna2011", "sites": "trees-on-the-shore-1.md cores",
          "rule": "earliest quarter (early: tenth, late: middle) of sound cores by coast faced", "said": said}
    e.pop("countries", None)
    json.dump(e, open(f"{out}/edges_shore{tag}.json", "w"), indent=1)
    print(tag or "main", {t: se[i] for i, t in enumerate(base["taxa"])})
print(json.dumps(said, indent=0))
