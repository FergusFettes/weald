"""Building #2. Does the Highland map distinguish the two trial fits?"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from highland_map_report import DEPTHS, STOCKS, check_stocks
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


def ranking():
    original = pd.read_csv(Path(__file__).with_suffix(".csv"))
    low = original[original["count"].eq("low")]
    high = pd.read_csv(Path(__file__).with_name("highland_onset_high.csv"))
    if not high["count"].eq("high").all():
        raise ValueError("expected high-count rerun")
    print("discarded high-count rows at capacity", original.peak.eq(3072).sum())
    check_stocks(low)
    check_stocks(high, slots=6144)
    rows = pd.concat([low, high], ignore_index=True)
    rules = ["preset", "birch", *[f"sown_pine_{cm}" for cm in onsets()]]
    keys = [*KEY, "growth"]
    expected = pd.MultiIndex.from_product(
        [(400, 1000), INTERIOR, ("high", "low"), (2, 4), (1, 4), (1, 2, 3), rules],
        names=keys,
    )
    indexed = rows.set_index(keys, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(indexed.index, expected.sort_values())
    if not rows.entry.eq("hard").all() or rows.area.eq(0).any():
        raise ValueError("expected original entry and occupied woods")
    indexed["pine_area"] = indexed.pine * indexed.area / 100
    indexed["majority"] = indexed.pine.gt(50)
    print("peak", rows.peak.max())
    for year, group in indexed.groupby("year"):
        print(group.groupby("growth")[STOCKS].mean().round(2))
        print(year, group.groupby(["cm", "growth"])[STOCKS].mean().round(2))
        print(group.majority.groupby(["cm", "growth"]).sum().unstack())
        stocks = group[[*STOCKS, "pine_area"]].unstack("growth")
        delta = stocks.copy()
        for column in stocks.columns.levels[0]:
            delta[column] = stocks[column].sub(stocks[column].preset, axis=0)
        print("paired means", delta.groupby("seed").mean().T.round(2))
        print("pine points", delta.pine.groupby(["cm", "seed"]).mean().round(2))
        gap = delta.pine.sub(delta.pine.birch, axis=0)
        print("pine fit below birch", gap.lt(0).groupby("cm").sum())
        fits = gap[rules[2:]]
        for levels in (["count", "cm", "seed"], ["cm", "seed"]):
            means = fits.groupby(levels).mean()
            print("smallest gap by group", levels, means.min().round(2))
            print("exceptions", means[means.min(axis=1) <= 0].round(2))
        flips = fits.min(axis=1).lt(0) & fits.max(axis=1).gt(0)
        print(stocks.pine[flips])
        print("ranking reversals", flips.groupby(["cm", "count"]).sum())
        print(
            "trial spread",
            (delta.pine.sown_pine_17 - delta.pine.sown_pine_10)
            .groupby(["cm", "seed"])
            .mean()
            .unstack()
            .round(2),
        )


if __name__ == "__main__":
    check_growth()
    compare()
    ranking()
