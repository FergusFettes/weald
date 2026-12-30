"""Building #2. Check the full grid and compare one change at a time."""

import sys
from itertools import product

import numpy as np
import pandas as pd

DEPTHS = ("4", "5", "10", "35")
STOCKS = ["pine", "birch", "rowan", "stems", "area"]


def check_stocks(df, *, slots=3072):
    if not df.peak.between(0, slots, inclusive="left").all():
        raise ValueError("invalid peak or full patch")
    empty = df.area.eq(0)
    if (
        not empty.equals(df.stems.eq(0))
        or not df.loc[empty, STOCKS[:3]].isna().all().all()
    ):
        raise ValueError("inconsistent empty woods")
    live = df.loc[~empty, STOCKS]
    if not np.isfinite(live).all().all() or (live < 0).any().any():
        raise ValueError("invalid stocks")
    np.testing.assert_allclose(live[STOCKS[:3]].sum(axis=1), 100, rtol=0, atol=2e-6)


def read(paths):
    df = pd.concat(pd.read_csv(p, dtype={"cm": str}) for p in paths)
    keys = [
        "entry",
        "growth",
        "cm",
        "year",
        "count",
        "birch_cells",
        "rowan_cells",
        "seed",
    ]
    design = [("dry", "dry", "dry")]
    design.extend(product(["hard"], ["preset", "pine", "paired"], ["2", *DEPTHS]))
    design.extend(product(["shared"], ["preset", "paired"], ["2", "4", "5"]))
    expected = {
        (*arm, *case)
        for arm in design
        for case in product((400, 1000), ("low", "high"), (2, 4), (1, 4), (1, 2, 3))
    }
    actual = set(df[keys].itertuples(index=False, name=None))
    if expected != actual or len(df) != len(expected):
        raise ValueError(
            ("missing or repeated runs", expected - actual, actual - expected)
        )
    check_stocks(df)
    # The curves are identical at constant depths beyond 7 cm.
    same = df[df.cm.isin(["10", "35"]) & df.growth.ne("pine")]
    return pd.concat([df, same.assign(entry="shared")])


def contrasts(df):
    # Balanced grid of bog woods, excluding the adult mortality treatment.
    keys = ["entry", "growth", "cm", "count", "birch_cells", "rowan_cells", "seed"]
    pine = df[df.cm.isin(DEPTHS)].set_index(keys).pine
    if pine.isna().any():
        raise ValueError("empty wood in contrast")
    grid = pine.drop("pine", level="growth")
    for axis, a, b in zip(
        keys,
        ["hard", "preset", "35", "low", 2, 1],
        ["shared", "paired", "4", "high", 4, 4],
    ):
        yield axis, grid.xs(b, level=axis) - grid.xs(a, level=axis)
    hard = pine.xs("hard", level="entry")
    yield "pine alone", hard["pine"] - hard["preset"]
    yield "then birch", hard["paired"] - hard["pine"]
    yield "both, hard entry", hard["paired"] - hard["preset"]


def report(df):
    for year, block in df.groupby("year"):
        print(
            year, "mean paired change and mean absolute change in pine points per seed"
        )
        for axis, d in contrasts(block):
            print(
                axis,
                d.groupby("seed").mean().round(2).tolist(),
                d.abs().groupby("seed").mean().round(2).tolist(),
            )
        print(
            "Means over three seeds. Last two columns count pine majorities and empty woods."
        )
        by = block.assign(over=block.pine.gt(50), empty=block.stems.eq(0)).groupby(
            ["count", "cm", "entry", "growth", "birch_cells", "rowan_cells"]
        )
        print(
            by.agg(dict.fromkeys(STOCKS, "mean") | {"over": "sum", "empty": "sum"})
            .round(3)
            .to_string()
        )


if __name__ == "__main__":
    report(read(sys.argv[1:]))
