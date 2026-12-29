"""Building, #2. Read highland_growth.sh's annual balances, in seed order."""

import json
import sys
from pathlib import Path

import numpy as np

DRY = "whole"
BOG = "whole+bog"
PAIRED = BOG + "+birchpaired"
BASE = {
    DRY: DRY,
    DRY + "+quickbirch": DRY,
    BOG: DRY,
    BOG + "+quickbirch": BOG,
    PAIRED: BOG,
    PAIRED + "+winter": PAIRED,
    PAIRED + "+shared": PAIRED,
    PAIRED + "+winter+shared": PAIRED,
}


def read(path, slots):
    runs = {}
    for line in Path(path).read_text().splitlines():
        run = json.loads(line)
        key = run["arm"], run["end"], run["seed"], run["year"]
        rows = run["rows"]
        if key in runs or run["year"] not in (400, 1000) or set(rows) != {"pine", "birch", "rowan"}:
            raise ValueError(key)
        if run["peak"] >= slots:
            raise ValueError(f"{key} filled {slots} slots")
        ba, ba5, stems = (sum(row[k] for row in rows.values()) for k in ("ba", "ba5", "stems"))
        runs[key] = [
            100 * rows["pine"]["ba"] / ba, 100 * rows["pine"]["ba5"] / ba5,
            stems, ba, 100 * rows["birch"]["ba"] / ba, 100 * rows["rowan"]["ba"] / ba,
            rows["birch"]["recruits"], run["peak"],
        ]
    return runs


def report(early, late, slots):
    runs = read(early, slots)
    repeat = read(late, slots)
    if len(runs) != 6 * len(BASE) or len(repeat) != 48:
        raise ValueError("expected both counts and three seeds for every arm")
    for key, values in repeat.items():
        if key[-1] == 400:
            np.testing.assert_allclose(values, runs[key], rtol=0, atol=1e-5)
        else:
            runs[key] = values
    table(runs, 400, BASE)
    table(runs, 1000, {k: PAIRED for k in BASE if k.startswith(PAIRED)})


def table(runs, year, bases):
    print(f"year_{year}:")
    for end in ("low", "high"):
        for arm, base in bases.items():
            x, y = (np.array([runs[k, end, s, year] for s in (1, 2, 3)]).T for k in (arm, base))
            print("  -", [end, arm, x[0].round(1).tolist(), (x[0] - y[0]).round(1).tolist(),
                          x[1].round(1).tolist(), (x[1] - y[1]).round(1).tolist(),
                          *x[2:7].mean(axis=1).round(1).tolist(), int(x[7].max())])


if __name__ == "__main__":
    report(sys.argv[1], sys.argv[2], 3072)
