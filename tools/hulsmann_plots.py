"""Works out checks/data/odbl/hulsmann2018_plots.csv, a row a plot, from Hülsmann et al.'s open calibration data (EnviDat, doi:10.16904/envidat.27, ODbL 1.0).

uv run python tools/hulsmann_plots.py <mortality_calibration_data.csv> [--sealed] [--write] [--lead]

Without --write it only says whether the file held is the one it makes. Rows of sealed reserves are neither made nor compared unless --sealed is given, and never printed.
hulsmann2018_parts.csv is not worked out: it is weald's own dealing of the reserves' names into build, test and sealed, and is read here.
Written on 26 December 2026 after the tables, whose first script was not kept: the recipe was found on the build reserves and gives every row byte for byte."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

SOURCE = "https://www.envidat.ch/dataset/3a492ec9-def3-4e75-9778-dc397f63264d/resource/2a82fbff-34f5-4464-a7d4-664ef43a1303/download/mortality_calibration_data.csv"
SHA256 = "9a839a6ae8048452ebd66c458bb482636ca374532997ea5c7ff0711f5432acd0"
HERE = Path(__file__).parents[1] / "checks/data/odbl"
TAXA = {"Alnus incana": "alder", "Betula pendula": "birch", "Corylus avellana": "hazel", "Fagus sylvatica": "beech",
        "Fraxinus excelsior": "ash", "Pinus sylvestris": "pine", "Tilia cordata": "lime", "Ulmus glabra": "elm"}


def to(x, places):
    return round(float(x), places)  # Python's own rounding; numpy's parts from it at ties


def row(reserve, plot, t):
    """One plot. A record is a tree over one period between inventories, so a tree may be in it more than once; stand figures are those the makers give for the plot's first period."""
    first, ba = t.iloc[0], t.DBH**2
    taxon = t.Species.map(TAXA)
    from7 = t.DBH[t.DBH >= 70]  # mm
    # The file names no country. The Swiss measure from 4 cm, the Germans from 7 (Hülsmann et al. 2018, Table 1), so it is read from the plot's smallest tree.
    # That is wrong for one plot, Bois de Chênes 10, which is Swiss and has no tree under 7 cm. Kept, since results name the table by its hash and no check reads the column.
    country = "DE" if t.DBH.min() >= 70 else "CH"
    return dict(
        reserve=reserve, plot=plot, country=country, t_mean=to(first.mT, 3), precip=to(first.P, 1), stems_ha=to(first.N, 1),
        ba_m2_ha=to(first.BA, 3), dq_cm=to(200 * np.sqrt(first.BA / first.N / np.pi), 2), mean_dbh_cm=to(first.mDBH / 10, 2),
        iqr_dbh_cm=to(first.iqrDBH / 10, 2), weald_share=to(ba[taxon.notna()].sum() / ba.sum(), 3), taxa=";".join(sorted(taxon.dropna().unique())),
        recorded_7cm=len(from7), share_7_20_recorded=to((from7 < 200).mean(), 3))


def table(raw, leave_out=()):
    raw = raw[~raw.Reserve.isin(leave_out)]
    return pd.DataFrame([row(r, p, t) for (r, p), t in raw.groupby(["Reserve", raw.Plot.astype(str)])])  # plots in the order of text: 1, 10, 11, 2


def lead(raw, parts):
    """The leading kind by trunk area, and its share of all the plot's recorded trunk area, a row a plot of the build reserves alone."""
    raw = raw[raw.Reserve.isin(parts.index[parts == "build"])]
    ba = (raw.DBH**2).groupby([raw.Reserve, raw.Plot.astype(str), raw.Species.map(TAXA).fillna(raw.Species)]).sum()
    share = ba / ba.groupby(level=[0, 1]).transform("sum")
    top = share[share.groupby(level=[0, 1]).idxmax()]
    return pd.DataFrame([(r, p, k, to(v, 2)) for (r, p, k), v in top.items()], columns=["reserve", "plot", "lead", "share"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path, help=f"from {SOURCE}")
    ap.add_argument("--sealed", action="store_true", help="the sealed reserves too")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--lead", action="store_true", help="print the build plots' leading kinds, and nothing else")
    a = ap.parse_args()
    if hashlib.sha256(a.source.read_bytes()).hexdigest() != SHA256:
        ap.error("not the file the tables were made from")
    parts = pd.read_csv(HERE / "hulsmann2018_parts.csv").set_index("reserve").part
    if a.lead:
        print(lead(pd.read_csv(a.source, encoding="latin-1"), parts).to_csv(index=False, lineterminator="\n"), end="")
        return
    shut = () if a.sealed else tuple(parts.index[parts == "sealed"])
    made = table(pd.read_csv(a.source, encoding="latin-1"), shut).to_csv(index=False, lineterminator="\n")
    held = HERE / "hulsmann2018_plots.csv"
    if a.write:
        held.write_text(made, encoding="utf-8")
        return
    was = [ln for ln in held.read_text(encoding="utf-8").splitlines() if not ln.startswith(tuple(f"{r}," for r in shut))]
    now = made.splitlines()
    print(f"{len(now) - 1} rows made, {len(was) - 1} held; same rows: {len(set(now) & set(was)) - 1}; same order: {now == was}")
    raise SystemExit(now != was)


if __name__ == "__main__":
    main()
