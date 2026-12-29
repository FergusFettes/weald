"""Building, issue 2. Paired changes from highland_balance JSON lines."""

import json
import sys
from pathlib import Path

import numpy as np


def report(path):
    runs = {}
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        key = r["arm"], r["year"], r["end"], r["seed"]
        assert key not in runs and r["peak"] < 3072
        rows = r["rows"]
        assert set(rows) == {"pine", "birch", "rowan"} and rows["rowan"]["stems"] == 0
        ba, ba5, stems = (sum(row[k] for row in rows.values()) for k in ("ba", "ba5", "stems"))
        b = rows["birch"]
        runs[key] = [
            100 * rows["pine"]["ba"] / ba, 100 * rows["pine"]["ba5"] / ba5,
            stems, ba, r["peak"], b["felled"], b["recruits"], b["ba"],
        ]
    assert len(runs) == 72
    for year in (400, 1000):
        for end in ("low", "high"):
            for summer, change in (("", "+winter"), ("+wetjul+winter", "+mean"), ("+dryjul+winter", "+mean")):
                base = "whole+bog" + summer
                a, b = (np.array([runs[arm, year, end, seed] for seed in (1, 2, 3)]).T for arm in (base, base + change))
                delta = b - a
                print(year, end, base, change)
                for x in (a, b):
                    print(x[0].round(1).tolist(), x[1].round(1).tolist(),
                          round(x[2].mean()), round(x[3].mean(), 1), int(x[4].max()))
                print("pine points, all and 5 cm", delta[:2].round(1).tolist())
                print("birch felled, entries, area", delta[5:].round(2).tolist())


if __name__ == "__main__":
    report(sys.argv[1])
