"""Building. One closed hectare, original bench weather and Rannoch gusts."""
import csv
import json
import os
import runpy
import sys


def batch(stands, *, rule="gales_roots"):
    os.environ.update(M="1", N=str(stands), REP="individuals", GPLACE="9", READ="200", RULE=rule)
    for kind in ("pine", "oak"):
        for spread in (".15", ".24999799999199993"):
            os.environ["SPREAD"] = spread
            for seed in ("1", "2", "3"):
                sys.argv = ["bench_box/stands_cell.py", kind, seed]
                runpy.run_path(sys.argv[0], run_name="__main__")


def score(lines, *, rule="gales_roots"):
    """Take the 200-year trunk-area marks on unrounded values."""
    rows = {}
    for line in lines:
        r = json.loads(line)
        assert r["M"] == 1 and r["rule"] == rule and r["gplace"] == 9
        end = r["at"]["200"]
        kind = r["kind"]
        area = end["ba_unrounded"]
        assert abs(area - end["ba_by_kind"][kind]) < .051
        passed = area < 56.5 if kind == "pine" else 30 <= area <= 41
        key = kind, r["N"], round(r["spread"], 2), r["seed"]
        assert key not in rows
        rows[key] = round(area, 4), int(passed), end["stems_all_ha"], end["stems7_ha"]
    assert set(rows) == {(k, n, s, i) for k in ("pine", "oak") for n in (1, 4, 9)
                         for s in (.15, .25) for i in (1, 2, 3)}
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("kind stands spread seed area200 passed stems200 stems7_200".split())
    for key, values in sorted(rows.items()):
        writer.writerow((*key, *values))


if __name__ == "__main__":
    if sys.argv[1:] == ["score"]:
        score(sys.stdin)
    else:
        for count in (1, 4, 9):
            batch(count)
