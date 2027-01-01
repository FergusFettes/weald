"""Building #9. Does oak hold on dry ground because drought slows its rivals more? (dry_oak.yaml)

uv run python experiments/dry_oak.py run ARM SEED     (ARM preset | all | loan; OAK_OUT, ~/tmp/dry-oak; about a minute)
uv run python experiments/dry_oak.py table

oak_first.py's lowland bench at the preset's middle with RAIN in place of 750 mm, so that the drought index is near Wicken's slopes' 0.75. No gaps, 600 years.
all: every kind but pine given oak's drought slope. loan: only those that borrow beech's, so beech keeps its own.
"""
import os
import sys
from pathlib import Path

import numpy as np
import oak_first as O

O.OUT = Path(os.environ.get("OAK_OUT", Path.home() / "tmp/dry-oak"))
O.SLOTS = int(os.environ.get("SLOTS", 2048))
RAIN = 560.0  # index 0.747
O.WOODS["dry"] = (*O.WOODS["lowland"][:2], RAIN)
LENT = tuple(k for k in O.A.KINDS if k not in ("oak", "beech", "pine"))  # no count of their own: beech's slope
SPAN = slice(590, 600)


def slope(kinds):
    from weald.processes.rates import DROUGHT_LINE_SETS
    b = DROUGHT_LINE_SETS["thornthwaite"][0]["oak"][1]
    return {"young_end": "middle", "drought_b": tuple((k, b) for k in kinds)}


def gusts(wood, seed, was=O.gusts):
    return was("lowland" if wood == "dry" else wood, seed)


O.gusts = gusts
ARMS = {"preset": (), "all": ("beech", *LENT), "loan": LENT}


def table():
    for a in ARMS:
        zs = O.load_runs("dry", a)
        if not zs:
            continue
        print(f"\n{a}, {len(zs)} seeds | oak, m2 a ha at 200, 300, 600: " + ", ".join(O.spread([O.rate(z, 'trunk', 'oak', slice(y - 10, y)) for z in zs], 2) for y in (200, 300, 600))
              + f" | share at 600 {O.spread([100 * O.rate(z, 'trunk', 'oak', SPAN) / z['trunk'][SPAN].sum(1).mean() for z in zs])} %")
        print("  oaks over 7 cm at 200, 300, 600: " + ", ".join(O.spread([O.rate(z, 'stems_7cm', 'oak', slice(y - 10, y)) for z in zs]) for y in (200, 300, 600))
              + "; past 7 cm a ha a year, 300 to 600: " + O.spread([O.rate(z, 'past_7cm', 'oak', O.LATE) for z in zs], 4))
        for y in (100, 300, 600):
            w = slice(y - 10, y)
            t = np.mean([z["trunk"][w].mean(0) for z in zs], 0)
            print(f"  year {y}: trunk {t.sum():.0f}, floor {O.spread([100 * z['floor'][w].mean() for z in zs])} % | " + ", ".join(f"{zs[0]['names'][j]} {t[j]:.1f}" for j in np.argsort(-t)[:6]))


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"] and len(sys.argv) == 4 and sys.argv[2] in ARMS:
        O.ARMS["dry_arm"] = slope(ARMS[sys.argv[2]])
        O.run("dry", "dry_arm", int(sys.argv[3]), name=sys.argv[2])
    elif sys.argv[1:] == ["table"]:
        table()
    else:
        sys.exit(__doc__)
