"""Building #2. Separate the effect of sown pine from that of fitted birch."""

from pathlib import Path

import pandas as pd
from highland_birch_only import KEY
from highland_map_report import DEPTHS, STOCKS, check_stocks, read

HERE = Path(__file__).parent


def load():
    old = read([HERE / "highland_map.csv"])
    old = old[old.entry.ne("dry")]
    new = pd.read_csv(HERE / "highland_sown.csv", dtype={"cm": str})
    check_stocks(new)
    keys = [*KEY, "entry"]

    def arm(df, name):
        return df[df.growth.eq(name)].set_index(keys).sort_index()

    control = old[old.entry.eq("hard") & old.cm.eq("5")]
    pd.testing.assert_frame_equal(
        arm(new, "preset"), arm(control, "preset"), check_exact=True
    )
    grid = new[new.growth.isin(["sown_pine", "sown"])]
    if len(grid) + len(control[control.growth.eq("preset")]) != len(new):
        raise ValueError("unknown treatment")
    # Hard and shared entry coincide above 7 cm at constant depth.
    same = grid[grid.cm.isin(["10", "35"])]
    grid = pd.concat([grid, same.assign(entry="shared")])
    for name in ("sown_pine", "sown"):
        pd.testing.assert_index_equal(arm(grid, name).index, arm(old, "preset").index)
    earlier = pd.read_csv(HERE / "highland_birch_only.csv", dtype={"cm": str})
    check_stocks(earlier)
    birch = earlier[earlier.growth.eq("birch")]
    pd.testing.assert_index_equal(arm(birch, "birch").index, arm(old, "pine").index)
    return pd.concat([old, grid, birch])


def report(df):
    for year, rows in df.groupby("year"):
        print(year, "peak", rows.peak.max())
        live = rows[rows.cm.isin(DEPTHS)]
        if live.pine.isna().any():
            raise ValueError("empty wood")
        keys = [k for k in KEY if k != "year"]
        hard = live[live.entry.eq("hard")].pivot(
            index=keys, columns="growth", values="pine"
        )
        for a, b in [
            ("preset", "sown_pine"),
            ("birch", "sown"),
            ("preset", "birch"),
            ("pine", "sown_pine"),
            ("paired", "sown"),
            ("sown_pine", "sown"),
        ]:
            d = hard[b] - hard[a]
            print(
                a,
                b,
                d.groupby("seed").mean().round(2).tolist(),
                d.abs().groupby("seed").mean().round(2).tolist(),
                d.groupby("cm").mean().round(2).to_dict(),
            )
        print(hard.gt(50).groupby("cm").sum())
        grid = live[~live.growth.isin(["pine", "paired", "birch"])]
        axes = dict(
            entry=("hard", "shared"),
            growth=("preset", "sown_pine"),
            cm=("35", "4"),
            count=("low", "high"),
            birch_cells=(2, 4),
            rowan_cells=(1, 4),
        )
        pine = grid.set_index([*axes, "seed"]).pine
        for key, (a, b) in axes.items():
            d = pine.xs(b, level=key) - pine.xs(a, level=key)
            print(key, d.abs().groupby("seed").mean().round(2).tolist())
        print(
            "Adding birch",
            (pine.xs("sown", level="growth") - pine.xs("sown_pine", level="growth"))
            .abs()
            .groupby("seed")
            .mean()
            .round(2)
            .tolist(),
        )
        by = rows.assign(over=rows.pine.gt(50)).groupby(
            ["growth", "entry", "count", "cm", "birch_cells", "rowan_cells"]
        )
        print(
            by.agg(dict.fromkeys(STOCKS, "mean") | {"over": "sum"}).round(3).to_string()
        )


if __name__ == "__main__":
    report(load())
