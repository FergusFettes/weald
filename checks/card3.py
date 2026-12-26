"""Shared by card 3: the 1971 plots grown by tools/pinewoods/ledger.py (growth, deaths and ingrowth per plot, BA by 2020 dbh
class), against the 2018-22 resurvey by dbh class on paired plots. Plots are not stem-tagged, so trees that stood in 1971 are
told by size: stems of 20 cm and more, which a stem under 5 cm in 1971 rarely reaches by 2020."""

import csv
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools" / "pinewoods"
OPEN_DIR = Path(os.environ.get("PINEWOODS_DIR", "PINEWOODS_DIR-is-not-set")) / "open"  # the folder seal.py writes
INPUTS = Path(os.environ.get("PINEWOODS_INPUTS", "PINEWOODS_INPUTS-is-not-set"))  # wold's weather and ground at the 18 woods
OUT = ROOT / "out" / "pinewoods-cards"
CUT = 20  # cm


def need():
    for p in (OPEN_DIR, INPUTS / "pinewoods-18-weather.csv", INPUTS / "pinewoods-18-ground.csv"):
        if not p.exists():
            raise FileNotFoundError(str(p))


def ledger():
    """Per wood (paired plots, mean over seeds): weald's BA from CUT cm, BA under it, and the ledger's growth, dead, ingrowth."""
    need()
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"ledger-{os.environ.get('WEALD_PRESET', 'default') or 'default'}.csv"
    cmd = [sys.executable, str(TOOLS / "ledger.py"), str(OPEN_DIR), str(INPUTS / "pinewoods-18-weather.csv"),
           str(INPUTS / "pinewoods-18-ground.csv"), str(out), "--growth-state", "diameter"]  # the model default
    if os.environ.get("WEALD_PRESET"):
        cmd += ["--preset", os.environ["WEALD_PRESET"]]
    subprocess.run(cmd, cwd=TOOLS, check=True, capture_output=True)
    sys.path.insert(0, str(TOOLS))
    from score import plots
    both = plots(OPEN_DIR / "PINEWOODS1971_SITE_INFO.csv", "Site_no", "Plot_no") & \
        plots(OPEN_DIR / "scots_pine_2022_site_info.csv", "SITE_NO_SP", "PLOT_NO")
    acc = defaultdict(list)
    for r in csv.DictReader(open(out)):
        k = (int(r["site"]), int(r["plot"]))
        if k not in both:
            continue
        big = sum(float(v) for c, v in r.items() if c.endswith(("ba_20-30", "ba_30-40", "ba_40-50", "ba_50-60", "ba_60-1000")))
        acc[k[0]].append((big, float(r["ba_m2ha"]) - big, float(r["growth"]), float(r["dead"]), float(r["ingrowth"])))
    return {s: np.mean(v, axis=0) for s, v in acc.items()}


def observed():
    """Per wood: (1971 BA from CUT cm, 2018-22 BA from CUT cm, 1971 BA 5-CUT, 2018-22 BA 5-CUT), per hectare."""
    sys.path.insert(0, str(TOOLS))
    from score import plots
    from sizes import EDGES, table
    both = plots(OPEN_DIR / "PINEWOODS1971_SITE_INFO.csv", "Site_no", "Plot_no") & \
        plots(OPEN_DIR / "scots_pine_2022_site_info.csv", "SITE_NO_SP", "PLOT_NO")
    t71 = table(OPEN_DIR / "PINEWOODS1971_TREE_DATA.csv", "Site_no", "Plot_no", "DBH", "Species", "Dead",
                lambda v: v.strip() == "D", both)
    t22 = table(OPEN_DIR / "scots_pine_2022_tree_data.csv", "SITE_NO", "PLOT_NO", "DBH", "SPECIES", "DEAD",
                lambda v: v.strip().lower() == "yes", both)
    k = list(EDGES).index(CUT)
    out = {}
    for s in {t for t, _ in both}:
        n = sum(1 for t, _ in both if t == s)
        a71 = sum(t71.get((s, p), np.zeros((2, len(EDGES) - 1))) for p in (True, False))[1] / n
        a22 = sum(t22.get((s, p), np.zeros((2, len(EDGES) - 1))) for p in (True, False))[1] / n
        out[s] = (a71[k:].sum(), a22[k:].sum(), a71[:k].sum(), a22[:k].sum())
    return out
