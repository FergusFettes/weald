"""Score the practice predictions against the 2018-22 open-wood survey: native live basal area >= 5 cm, equal-weight wood
MAE on paired plots, against B0 (no change) and B1 (x1.448), with a paired plot bootstrap; Achnashellach (20) reported,
not scored. Descriptive only (plan-2026-12-22.md).

uv run python tools/pinewoods/score.py <open extract dir> <predictions.csv> [more predictions.csv ...]"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

from practice import NONNATIVE, OPEN, site_id

B1 = 1.448
UNSCORED = {20}
NB = 2000


def observed(path: Path, sk, pk, dk, spk, deadk, isdead):
    out = {}
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            if not r[pk].strip():
                continue
            k = (site_id(r[sk]), int(float(r[pk])))
            out.setdefault(k, [0.0, 0.0])
            try:
                d = float(r[dk])
            except ValueError:
                continue
            sp = r[spk]
            if d < 5 or isdead(r[deadk]) or sp.startswith(NONNATIVE) or not sp.strip():
                continue
            out[k][0] += np.pi * (d / 200) ** 2 / 0.02
            out[k][1] += 1 / 0.02
    return out


def plots(path: Path, sk, pk):
    s = set()
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            if r[pk].strip() and int(float(r[pk])) <= 16:
                s.add((site_id(r[sk]), int(float(r[pk]))))
    return s


def main():
    d = Path(sys.argv[1])
    p71 = plots(d / "PINEWOODS1971_SITE_INFO.csv", "Site_no", "Plot_no")
    p22 = plots(d / "scots_pine_2022_site_info.csv", "SITE_NO_SP", "PLOT_NO")
    o71 = observed(d / "PINEWOODS1971_TREE_DATA.csv", "Site_no", "Plot_no", "DBH", "Species", "Dead", lambda v: v.strip() == "D")
    o22 = observed(d / "scots_pine_2022_tree_data.csv", "SITE_NO", "PLOT_NO", "DBH", "SPECIES", "DEAD",
                   lambda v: v.strip().lower() == "yes")
    for f in sys.argv[2:]:
        pred = {}
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                pred.setdefault((int(r["site"]), int(r["plot"])), []).append((float(r["ba_m2ha"]), float(r["stems_ha"])))
        woods = {}
        for s in OPEN:
            both = sorted(p for t, p in p71 & p22 if t == s)
            woods[s] = np.array([[o71.get((s, p), (0, 0))[0], o22.get((s, p), (0, 0))[0], np.mean([x[0] for x in pred[(s, p)]]),
                                  o71.get((s, p), (0, 0))[1], o22.get((s, p), (0, 0))[1], np.mean([x[1] for x in pred[(s, p)]])]
                                 for p in both])
        print(f"\n{f}\nwood  plots  BA71  BA22  weald   stems71 stems22 weald")
        for s, w in woods.items():
            m = w.mean(0)
            print(f"{s:4d}{'*' if s in UNSCORED else ' '} {len(w):4d}  {m[0]:5.1f} {m[1]:5.1f} {m[2]:6.1f}   {m[3]:6.0f} {m[4]:6.0f} {m[5]:6.0f}")
        sc = [s for s in OPEN if s not in UNSCORED]
        rng = np.random.default_rng(0)

        def maes(idx):
            m = np.array([woods[s][i].mean(0) for s, i in zip(sc, idx)])
            e = lambda pr: np.abs(pr - m[:, 1]).mean()
            return e(m[:, 0]), e(m[:, 0] * B1), e(m[:, 2])

        full = maes([np.arange(len(woods[s])) for s in sc])
        boot = np.array([maes([rng.integers(0, len(woods[s]), len(woods[s])) for s in sc]) for _ in range(NB)])
        print(f"BA MAE over {len(sc)} woods: B0 {full[0]:.2f}, B1 {full[1]:.2f}, weald {full[2]:.2f} m2/ha")
        for j, nm in ((0, "B0"), (1, "B1")):
            dd = boot[:, j] - boot[:, 2]
            lo, hi = np.percentile(dd, [2.5, 97.5])
            print(f"  {nm} - weald: {full[j] - full[2]:+.2f} (95% {lo:+.2f} to {hi:+.2f})")


if __name__ == "__main__":
    main()
