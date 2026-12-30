"""Building #2. Does the Highland map distinguish the two trial fits?"""

from unittest.mock import patch

import numpy as np
from highland_map_report import DEPTHS
from highland_sown import KEY, load
from sown_pine import TRIALS, fit, ramp
from wet_seedlings import RULES, growth

from weald.processes import rates

INTERIOR = (15, 20, 25, 30)


def onsets():
    return [fit([TRIALS[0]]), fit(TRIALS), fit([TRIALS[1]])]


def check_growth():
    old = [2, *map(int, DEPTHS)]
    depths = old + list(INTERIOR)
    print("cm", depths)
    increments = []
    with patch.dict(RULES, sown_pine={"seedling_wet": "sown_pine"}):
        for onset in onsets():
            with patch.dict(rates.SEEDLING_WET, pine_sown=ramp(onset)):
                trees = growth("sown_pine", np.array(depths) / 100, 1)
            increments.append(trees["pine"])
            print(onset, trees["pine"].round(3).tolist())
    spread = np.ptp(increments, axis=0)
    np.testing.assert_allclose(spread[: len(old)], 0, atol=1e-12)
    if not (spread[len(old) :] > 0).all():
        raise ValueError("new depths miss the fitted rise")


def compare():
    grid = load()
    rows = grid[grid.entry.eq("hard") & grid.cm.isin(DEPTHS)]
    area = rows.assign(pine_area=rows.pine * rows.area / 100)
    indexed = area.set_index(["growth", *KEY]).sort_index()
    for name in ("birch", "sown_pine"):
        difference = (
            indexed.loc[name, ["pine", "pine_area", "stems", "area"]]
            - indexed.loc["preset", ["pine", "pine_area", "stems", "area"]]
        )
        for year, pairs in difference.groupby("year"):
            shallow = pairs.drop("35", level="cm")
            print(year, name, "4–10 cm", shallow.groupby("seed").mean().round(2))
            print(
                "by depth",
                pairs.groupby("cm").pine_area.agg(["min", "mean", "max"]).round(2),
            )


if __name__ == "__main__":
    check_growth()
    compare()
