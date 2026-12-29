"""Building #4. Fit wet depression survival, then check the adjacent hinge."""
import numpy as np
from planting_positions import OFFSET, WET

from weald.processes import rates

# Fig. 6, deaths in % read by eye. Superficial, deep and very deep.
DEATHS = {"pine": [(84, 18, 24), (40, 20, 22)], "birch": [(61, 15, 15), (28, 18, 17)]}


def fit():
    for kind, rows in DEATHS.items():
        for position, deaths in zip(("depression", "hinge"), rows, strict=True):
            d = np.maximum(WET + OFFSET[position], 0)
            target = (100 - deaths[0]) / (100 - np.mean(deaths[1:]))
            old = rates.WET_SLOPE_ENTRY["hard" if kind == "pine" else "birch_hard"]
            print(kind, position, "observed, hard, planted", target,
                  *(float(rates.wet_slope_entry(d, pts).mean()) for pts in (old, rates.PLANTED_ENTRY[kind])))
            for cap in (0.30, 0.35, 0.43):
                x = np.minimum(d / cap, 1).mean()
                if position == "depression":
                    surface = np.clip((target - x) / (1 - x), 0, 1)
                    if cap == 0.35:
                        assert ((0, round(surface, 2)), (cap, 1)) == rates.PLANTED_ENTRY[kind]
                    print(cap, surface, x + surface * (1 - x))


if __name__ == "__main__":
    fit()
