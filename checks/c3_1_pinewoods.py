"""3.1 Fifty years in the open Scots pine woods. Every 1971 plot (Bunce, Shaw & Wood 2015) a 200 m2 patch of individuals,
started from its own native trees and grown 1971-2020 on wold's yearly weather (tools/pinewoods/practice.py, primary
settings); native live basal area from 5 cm against the 2018-22 resurvey on paired plots (Smart, Wood, Seaton et al. 2023),
as tools/pinewoods/score.py: an equal-weight wood MAE over the 17 scored open woods, Achnashellach (20) reported only.
The nine set-aside woods are not in this card. Baselines: B0 no change, B1 x1.448, both in-sample."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools" / "pinewoods"
OPEN_DIR = Path(os.environ.get("PINEWOODS_DIR", Path.home() / "tmp/pinewoods/open"))
INPUTS = Path.home() / "orchestrator/tree-lib/data"
OUT = Path.home() / "tmp/pinewoods/cards"

CHECK = dict(
    id="3.1", mark="weald's wood MAE under B0's and B1's, the paired bootstrap's 95 % interval above 0 for each",
    data=[str(OPEN_DIR), str(INPUTS / "pinewoods-18-weather.csv"), str(INPUTS / "pinewoods-18-ground.csv")],
    licence="Open Government Licence v3: Contains data supplied by UK Centre for Ecology & Hydrology",
    kind="split", parts=["build"],
    expected="default rules: weald loses to B1 and does not beat B0 inside the band; MAE 7-14 m2/ha against B1's 5-8; FAIL. "
             "All 17 woods are build: they were scored in the practice runs of 22-23 December, and B1 is fitted to them.",
    levels=["standard"], minutes=15,
)


def run(level, data):
    for p in (OPEN_DIR, INPUTS / "pinewoods-18-weather.csv", INPUTS / "pinewoods-18-ground.csv"):
        if not p.exists():
            raise FileNotFoundError(str(p))
    OUT.mkdir(parents=True, exist_ok=True)
    pred = OUT / "pred.csv"
    subprocess.run([sys.executable, str(TOOLS / "practice.py"), str(OPEN_DIR), str(INPUTS / "pinewoods-18-weather.csv"),
                    str(INPUTS / "pinewoods-18-ground.csv"), str(pred)], cwd=TOOLS, check=True, capture_output=True)
    sys.path.insert(0, str(TOOLS))
    import score as S

    d = OPEN_DIR
    p71 = S.plots(d / "PINEWOODS1971_SITE_INFO.csv", "Site_no", "Plot_no")
    p22 = S.plots(d / "scots_pine_2022_site_info.csv", "SITE_NO_SP", "PLOT_NO")
    o71 = S.observed(d / "PINEWOODS1971_TREE_DATA.csv", "Site_no", "Plot_no", "DBH", "Species", "Dead", lambda v: v.strip() == "D")
    o22 = S.observed(d / "scots_pine_2022_tree_data.csv", "SITE_NO", "PLOT_NO", "DBH", "SPECIES", "DEAD",
                     lambda v: v.strip().lower() == "yes")
    pr = {}
    import csv
    for r in csv.DictReader(open(pred)):
        pr.setdefault((int(r["site"]), int(r["plot"])), []).append(float(r["ba_m2ha"]))
    sc = [s for s in S.OPEN if s not in S.UNSCORED]
    woods = {s: np.array([[o71.get((s, p), (0, 0))[0], o22.get((s, p), (0, 0))[0], np.mean(pr[(s, p)])]
                          for p in sorted(p for t, p in p71 & p22 if t == s)]) for s in sc}

    def maes(idx):
        m = np.array([woods[s][i].mean(0) for s, i in zip(sc, idx)])
        return [np.abs(x - m[:, 1]).mean() for x in (m[:, 0], m[:, 0] * S.B1, m[:, 2])]

    full = maes([np.arange(len(woods[s])) for s in sc])
    rng = np.random.default_rng(0)
    boot = np.array([maes([rng.integers(0, len(woods[s]), len(woods[s])) for s in sc]) for _ in range(S.NB)])
    lo = {nm: float(np.percentile(boot[:, j] - boot[:, 2], 2.5)) for j, nm in ((0, "B0"), (1, "B1"))}
    return dict(value=float(full[2]), unit="m2/ha, wood MAE of native basal area", baseline=float(full[1]), n=len(sc),
                passed=bool(lo["B0"] > 0 and lo["B1"] > 0),
                parts={"B0": float(full[0]), "B0_minus_weald_lo": lo["B0"], "B1_minus_weald_lo": lo["B1"]},
                note="baseline is B1 (x1.448, fitted to these woods)")
