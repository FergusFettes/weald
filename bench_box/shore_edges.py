"""Seed's entry dates by the coast each edge faces: the date by which the earliest quarter of sound continental cores have
the tree at Lisitsyna 2011's 'stands in the region' share (librarian trees-on-the-shore-1.md, its rule and its cores);
early and late files take the earliest tenth and the middle. An edge with under 4 cores keeps today's date. Run: uv run python -I shore_edges.py <cores.csv> <edges.json> <out dir>"""
import csv
import json
import sys

SHARE = {"hazel": 1, "oak": 1.5, "elm": 0.5, "lime": 0.5, "ash": 0.5, "alder": 2.5, "beech": 1, "birch": 5, "pine": 10}
BEFORE = {"birch": 12700.0, "pine": 12700.0}  # there before 12,700 on both shores (the note); the rule looks only after 12,000
MIN_CORES = 4  # the note's bold rows; fewer is a guide only
QUANT = {"": 0.25, "_early": 0.10, "_late": 0.50}


def coast(lon, lat):
    if 46.5 <= lat <= 50.5 and -5.5 <= lon < 2:
        return 0  # south shore, NW France: weald's south edge
    if 49.5 <= lat <= 53.7 and 2 <= lon <= 8:
        return 1  # east shore, Belgium, Netherlands, Rhineland: the east edge


def sound(r):
    f = lambda x: float(x) if x not in ("", "NA") else None  # noqa: E731
    a, b, alt = f(r["first_bp"]), f(r["sample_before_bp"]), f(r["alt_m"]) or 0
    if a is None or b is None or a > 12000 or b - a > 500 or alt > 450 or (f(r["core_starts_bp"]) or 0) < a + 200:
        return None
    y = f(r["years_to_nearest_14c"])
    if not r["age_type"].startswith(("Varve", "Calendar")) and (y is None or y > 500):
        return None
    return a


def q(v, p):
    v = sorted(v, reverse=True)
    i = (len(v) - 1) * p
    a = int(i)
    return v[a] + (v[min(a + 1, len(v) - 1)] - v[a]) * (i - a)


rows, base, out = list(csv.DictReader(open(sys.argv[1]))), json.load(open(sys.argv[2])), sys.argv[3]
dates = {t: ([], []) for t in SHARE}
for r in rows:
    t = r["tree"]
    if t in SHARE and float(r["share_pct"]) == SHARE[t]:
        c, a = coast(float(r["lon"]), float(r["lat"])), sound(r)
        if c is not None and a is not None:
            dates[t][c].append(a)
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
