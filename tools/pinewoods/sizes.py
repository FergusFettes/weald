"""Where the open woods' basal area changed, 1971 to 2018-22: native live stems >= 5 cm and BA by dbh class on matched
plots, per wood and summed. Development data: for diagnosis only. Plots are not stem-tagged, so this gives classes, not trees.

uv run python tools/pinewoods/sizes.py <open extract dir> [wood ...]"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

from practice import NONNATIVE, OPEN, site_id
from score import plots

EDGES = (5, 10, 20, 30, 40, 50, 60, 1000)


def table(path, sk, pk, dk, spk, deadk, isdead, keep):
    out = {}
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            if not r[pk].strip():
                continue
            k = (site_id(r[sk]), int(float(r[pk])))
            if k not in keep:
                continue
            try:
                d = float(r[dk])
            except ValueError:
                continue
            sp = r[spk]
            if d < 5 or isdead(r[deadk]) or sp.startswith(NONNATIVE) or not sp.strip():
                continue
            c = int(np.searchsorted(EDGES, d, side="right")) - 1
            a = out.setdefault((k[0], sp.startswith("Pinus")), np.zeros((2, len(EDGES) - 1)))
            a[0, c] += 1 / 0.02
            a[1, c] += np.pi * (d / 200) ** 2 / 0.02
    return out


def main():
    d = Path(sys.argv[1])
    woods = [int(w) for w in sys.argv[2:]] or list(OPEN)
    both = plots(d / "PINEWOODS1971_SITE_INFO.csv", "Site_no", "Plot_no") & \
        plots(d / "scots_pine_2022_site_info.csv", "SITE_NO_SP", "PLOT_NO")
    n = {s: sum(1 for t, _ in both if t == s) for s in OPEN}
    t71 = table(d / "PINEWOODS1971_TREE_DATA.csv", "Site_no", "Plot_no", "DBH", "Species", "Dead",
                lambda v: v.strip() == "D", both)
    t22 = table(d / "scots_pine_2022_tree_data.csv", "SITE_NO", "PLOT_NO", "DBH", "SPECIES", "DEAD",
                lambda v: v.strip().lower() == "yes", both)
    z = np.zeros((2, len(EDGES) - 1))
    print("classes", [f"{a}-{b}" for a, b in zip(EDGES[:-1], EDGES[1:])])
    for s in woods + ["all"]:
        ws = woods if s == "all" else [s]
        for pine in (True, False):
            a71 = sum(t71.get((w, pine), z) / n[w] for w in ws) / len(ws)
            a22 = sum(t22.get((w, pine), z) / n[w] for w in ws) / len(ws)
            lab = "pine " if pine else "other"
            print(f"{s!s:>4} {lab} stems/ha 1971 {np.round(a71[0]).astype(int)}  2022 {np.round(a22[0]).astype(int)}")
            print(f"{'':4} {lab} BA m2/ha 1971 {np.round(a71[1], 1)}  2022 {np.round(a22[1], 1)}")


if __name__ == "__main__":
    main()
