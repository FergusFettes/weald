"""Building #9. Does oak hold at any number of young the counts with parents allow? The bench of oak_first.py (oak_counted.yaml).

Every kind but oak and ash (and beech, where given) at the middle of its own count, rowan at hazel's low as the preset lends it.

uv run python experiments/oak_counted.py run WOOD OAK ASH GAPS SEED [BEECH [dieback]]   (WOOD lakes | lowland; OAK, ASH, BEECH young a m2 of crown a year; GAPS 0 | 1;
    dieback: ash dieback, high end of its deaths, 5 % of ash spared and not by seed, from year 150)
uv run python experiments/oak_counted.py end WOOD ARM SEED     (ARM low | ruler | today: the preset at its low end, every kind at its middle, the high end)
uv run python experiments/oak_counted.py thin WOOD ARM SEED    (the same, or sweden: 0.037, 0.42, 0.22; thinned by lot to 30 m2 of trunk a ha every five years)
uv run python experiments/oak_counted.py lit ARM SEED     (low | ruler | today in the light wood: lowland, gaps, ash dieback from year 150; today needs SLOTS=4096)
uv run python experiments/oak_counted.py table
uv run python experiments/oak_counted.py roof      (woods without gaps: young past 1.3 m a year a m2 of crown, years 300 to 600, to set beside counts in standing woods)
"""
import os
import sys
from pathlib import Path

import numpy as np
import oak_first as O

O.OUT = Path(os.environ.get("OAK_OUT", Path.home() / "tmp/oak-counted"))
O.SLOTS = int(os.environ.get("SLOTS", 2048))
START, END = slice(290, 300), slice(590, 600)
ILL_FROM = int(os.environ.get("ILL_FROM", 150))
KEEP = 1.25  # oak's trunk area at 600 over 300, mean of seeds: over it oak rises, under one over it oak falls, between it holds


def arm(oak, ash, gaps, beech=None):
    young = dict(O.MIDDLE["young_m2"]) | {"rowan": 0.042, "ash": float(ash), "oak": float(oak)} | ({"beech": float(beech)} if beech else {})
    name = f"oak{oak}_ash{ash}_{f'beech{beech}_' if beech else ''}{'gaps' if int(gaps) else 'none'}"
    O.ARMS[name] = {"young_m2": tuple(young.items())} | (O.GAPS if int(gaps) else {})
    return name


def dieback(name):
    """The same arm with ash dieback alone: elm disease stays off, so one thing moves."""
    from weald.run.boxes import BOXES
    O.ARMS[name + "_dieback"] = O.ARMS[name] | {"disease": "high", "mortality": (*BOXES["mortality"], "ash_dieback")}
    return name + "_dieback"


def table():
    print("Oak, mean of seeds [lowest, highest]: share of trunk % at 300 and 600, stems over 7 cm a ha at 600, trunk area at 600 over 300")
    names = sorted({p.name.rsplit("-", 1)[0] for p in O.OUT.glob("*-oak*.npz")}, key=lambda n: (n.split("-")[0], "none" not in n, n))
    for name in names:
        zs = O.load_runs(*name.split("-"))
        i = list(zs[0]["names"]).index("oak")

        def share(w, zs=zs, i=i):
            return [100 * z["trunk"][w, i].mean() / z["trunk"][w].mean(0).sum() for z in zs]
        a, b = (np.array([z["trunk"][w, i].mean() for z in zs]) for w in (START, END))
        ratio = b.mean() / a.mean()
        says = "rises" if ratio > KEEP else "falls" if ratio < 1 / KEEP else "holds"
        by = " ".join(f"{np.mean([z['stems_7cm'][y - 10:y, i].mean() for z in zs]):.0f}" for y in range(100, 601, 100))
        top = np.mean([z["trunk"][END].mean(0) / z["trunk"][END].mean(0).sum() for z in zs], 0)
        first = ", ".join(f"{zs[0]['names'][j]} {100 * top[j]:.0f}" for j in np.argsort(-top)[:5])
        print(f"{name:32s} {len(zs)} seeds | 300: {O.spread(share(START))} | 600: {O.spread(share(END))} | stems {O.spread([z['stems_7cm'][END, i].mean() for z in zs])}"
              f" | x {ratio:.2f} {O.spread(b / np.maximum(a, 1e-9), 2)[5:]} {says} | stems by century {by} | trunk {first}; not oak, ash or beech "
              f"{100 * (1 - sum(top[list(zs[0]['names']).index(k)] for k in ('oak', 'ash', 'beech'))):.0f}, all {np.mean([z['trunk'][END].sum(1).mean() for z in zs]):.0f} m2/ha, "
              f"floor light {np.mean([100 * z['floor'][END].mean() for z in zs]):.0f} %")


def roof():
    first = os.environ.get("OAK_FIRST", Path.home() / "tmp/oak-first")  # oak_first.py's runs, for its arms without gaps
    for where, names in ((O.OUT, None), (Path(first), ("today", "entry", "middle", "middle_entry"))):
        O.OUT = where
        for wood in ("lakes", "lowland"):
            for name in names or sorted({p.name.rsplit("-", 1)[0].split("-", 1)[1] for p in where.glob(f"{wood}-*_none-*.npz")}):
                if zs := O.load_runs(wood, name):
                    r = {k: sum(O.rate(z, "past_1.3m", k, O.LATE) for z in zs) / sum(O.rate(z, "crown", k, O.LATE) for z in zs) for k in ("oak", "ash", "beech")}
                    print(f"{wood:8s}{name:34s} " + " ".join(f"{k} {v:.5f}" for k, v in r.items()) + f" | ash to oak {r['ash'] / r['oak']:.1f}, beech to oak {r['beech'] / r['oak']:.1f}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"] and len(sys.argv) in (7, 8, 9):
        wood, oak, ash, gaps, seed = sys.argv[2:7]
        name, ill = arm(oak, ash, gaps, *sys.argv[7:8]), sys.argv[8:] == ["dieback"]
        sick = dieback(name) if ill else None
        O.run(wood, name, int(seed), int(os.environ.get("YEARS", O.YEARS)), then=(ILL_FROM, sick) if ill else None, name=sick)
    elif sys.argv[1:2] in (["end"], ["thin"]) and len(sys.argv) == 5:
        name, thinned = sys.argv[3], sys.argv[1] == "thin"
        if name == "sweden":
            name = arm("0.037", "0.42", "0", "0.22")
        O.run(sys.argv[2], name, int(sys.argv[4]), int(os.environ.get("YEARS", O.YEARS)), name=name + "_thin" * thinned, thin=30.0 if thinned else None)
    elif sys.argv[1:2] == ["lit"] and len(sys.argv) == 4:
        base = {"low": "low_gaps", "ruler": "ruler_gaps", "today": "gaps"}[sys.argv[2]]
        sick = dieback(base)
        O.run("lowland", base, int(sys.argv[3]), int(os.environ.get("YEARS", O.YEARS)), then=(ILL_FROM, sick), name=sys.argv[2] + "_lit")
    elif sys.argv[1:] == ["table"]:
        table()
    elif sys.argv[1:] == ["roof"]:
        roof()
    else:
        sys.exit(__doc__)
