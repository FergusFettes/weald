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


def report(path):
    import pandas as pd
    from highland_map_report import STOCKS, check_stocks

    df = pd.read_csv(path)
    check_stocks(df)
    print("peak", df.peak.max())
    keys = ["cm", "count", "birch_cells", "rowan_cells", "seed"]
    grid = pd.MultiIndex.from_product(
        [[3, 5, 7, 10, 35], ["high", "low"], [2, 4], [1, 4], [1, 2, 3]], names=keys
    )
    assert set(df.entry) == {"hard", "planted"} and set(df.year) == {400} and set(df.growth) == {"paired"}

    def arm(name):
        a = df[df.entry.eq(name)].set_index(keys).sort_index()
        pd.testing.assert_index_equal(a.index, grid)
        return a[STOCKS]

    base, new = arm("hard"), arm("planted")
    pd.testing.assert_frame_equal(base.loc[35], new.loc[35], check_exact=True)
    delta = new - base
    print("mean stocks", df.groupby(["cm", "entry"])[STOCKS].mean().round(3))
    print("paired changes by depth and seed", delta.groupby(["cm", "seed"]).mean().round(3))
    print(delta.pine.groupby(["cm", "count"]).agg(["min", "mean", "max"]).round(2))
    for a in (base, new):
        print("pine majorities", a.pine.gt(50).groupby("cm").sum().to_dict())


if __name__ == "__main__":
    import sys

    fit()
    if len(sys.argv) > 1:
        report(sys.argv[1])
