"""Building #1. Is it weald's trunk that keeps its floor dark? Both woods held at the reserves' 37 m2 a hectare. (hold_trunk.yaml)

uv run python experiments/hold_trunk.py run WOOD ARM SEED     (WOOD lakes | lowland, ARM free | held; OAK_OUT, ~/tmp/hold-trunk; about a minute)
uv run python experiments/hold_trunk.py table

oak_first.py's woods at the preset's middle, 600 years. held: from year 200, every five years, each kind and each thickness loses the same share, down to 37 m2.
"""
import os
import sys
from pathlib import Path

import numpy as np
import oak_first as O

O.OUT = Path(os.environ.get("OAK_OUT", Path.home() / "tmp/hold-trunk"))
O.SLOTS = int(os.environ.get("SLOTS", 2048))
HELD, FROM, STEP = 37.0, 200, 5
SPANS = (slice(200, 300), slice(300, 600))


def table():
    for wood in ("lakes", "lowland"):
        zs = {a: O.load_runs(wood, a) for a in ("free", "held")}
        for w in SPANS:
            print(f"\n{wood}, years {w.start} to {w.stop}")
            last = np.arange(w.start + STEP - 1, w.stop, STEP)  # the year just before each cut
            for a, v in zs.items():
                mean, before = ([100 * z["floor"][i].mean() for z in v] for i in (w, last))
                trunk, top = [z["trunk"][w].sum(1).mean() for z in v], np.mean([z["trunk"][w].mean(0) / z["trunk"][w].mean(0).sum() for z in v], 0)
                print(f"  {a}: trunk {O.spread(trunk)} | floor, mean {O.spread(mean)} %, before each cut {O.spread(before)} % | stems over 7 cm {O.spread([z['stems_7cm'][w].sum(1).mean() for z in v], 0)}"
                      f" | " + ", ".join(f"{v[0]['names'][j]} {100 * top[j]:.0f}" for j in np.argsort(-top)[:5]))
                print("     past 1.3 m, a ha a year: " + ", ".join(f"{k} {O.spread([O.rate(z, 'past_1.3m', k, w) for z in v], 2)}" for k in ("oak", "ash", "beech"))
                      + " | to 7 cm: " + ", ".join(f"{k} {O.spread([O.rate(z, 'past_7cm', k, w) for z in v], 2)}" for k in ("oak", "ash", "beech")))


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"] and len(sys.argv) == 5 and sys.argv[3] in ("free", "held"):
        O.run(sys.argv[2], "ruler", int(sys.argv[4]), name=sys.argv[3], thin=HELD if sys.argv[3] == "held" else np.inf, evenly=FROM)
    elif sys.argv[1:] == ["table"]:
        table()
    else:
        sys.exit(__doc__)
