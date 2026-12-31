"""Writes the arms of growth_size.yaml for pine_leaf_stand.py: deaths by growth and size as counted, and its ends.
args: adult-death-by-growth.csv out.json"""
import csv
import json
import sys

from weald.processes import rates

STEPS = ("under 0.03", "0.03 to 0.1", "0.1 to 0.2", "0.2 to 0.3", "0.3 to 0.5", "over 0.5")
C = {(r["kind"], r["cm_from"], r["growth_cm_a_year"]): r for r in csv.DictReader(open(sys.argv[1]))}


def read(kind, size, step, col, else_):
    c = C.get((kind, size, step))
    return else_ if c is None or int(c["reserves"]) < 3 else float(c[col] or c["death_pct_a_year"])


def table(col):
    by_size = {k: [[read(k, z, s, col, None) for s in STEPS] for z in ("7", "15", "30")] for k in rates.GROWTH_DEATH}
    pooled = {k: [read(k, "10", s, col, v[i]) for i, s in enumerate(STEPS)] for k, v in rates.GROWTH_DEATH.items()}
    return by_size, pooled


held = {k: [list(r) for r in v] for k, v in rates.GROWTH_DEATH_BY_SIZE.items()}
assert table("death_pct_a_year")[0] == held, "rates.GROWTH_DEATH_BY_SIZE is not the file's"
base = {"DEATHS": "growth_size", "ALSO": json.dumps({"growth_mean": 10})}
arms = {"sized": base, "sized_next": base | {"RATES": json.dumps({"GROWTH_DEATH_THIN": "next"})},
        "sized_nogale": base | {"ALSO": json.dumps({"growth_mean": 10, "disturbance": "none"})}}
for end, col in (("low", "low90"), ("high", "high90")):
    s, p = table(col)
    arms[f"sized_{end}"] = base | {"RATES": json.dumps({"GROWTH_DEATH_BY_SIZE": s, "GROWTH_DEATH": p})}
json.dump(arms, open(sys.argv[2], "w"))
print(list(arms))
