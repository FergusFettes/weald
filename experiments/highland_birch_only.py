"""Building #2. Compare changing birch first with changing it after pine."""

from pathlib import Path

import pandas as pd
from highland_map_report import DEPTHS, STOCKS, check_stocks, read

HERE = Path(__file__).parent
KEY = ["year", "cm", "count", "birch_cells", "rowan_cells", "seed"]


def compare():
    old = read([HERE / "highland_map.csv"])
    old = old[old.entry.eq("hard")]
    new = pd.read_csv(HERE / "highland_birch_only.csv", dtype={"cm": str})
    if set(new.entry) != {"hard"} or set(new.growth) != {"preset", "birch"}:
        raise ValueError("unexpected treatment")

    def arm(df, name):
        return df[df.growth.eq(name)].set_index(KEY).sort_index()

    preset = arm(old, "preset")
    repeat = preset.loc[preset.index.get_level_values("cm") == "5"]
    pd.testing.assert_frame_equal(arm(new, "preset"), repeat, check_exact=True)
    birch = arm(new, "birch")
    pd.testing.assert_index_equal(birch.index, preset.index)
    check_stocks(new)
    print("peak", birch.peak.max())
    shares = pd.concat(
        {g: arm(old, g).pine for g in ("preset", "pine", "paired")}
        | {"birch": birch.pine},
        axis=1,
    )
    for year, rows in shares.groupby("year"):
        live = rows.loc[rows.index.get_level_values("cm").isin(DEPTHS)]
        if live.isna().any().any():
            raise ValueError("empty wood")
        first = live.birch - live.preset
        second = live.paired - live.pine
        for name, d in {
            "birch first": first,
            "birch second": second,
            "interaction": second - first,
            "pine second": live.paired - live.birch,
        }.items():
            print(year, name, d.groupby("seed").mean().round(2).tolist())
            print(d.groupby("cm").agg(["min", "mean", "max"]).round(2))
        print("majorities", live.gt(50).sum().to_dict())
        print(live.gt(50).groupby(["cm", "count", "birch_cells"]).sum())
    print(
        birch.assign(over=birch.pine.gt(50))
        .groupby(["year", "cm", "count"])[[*STOCKS, "over"]]
        .mean()
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    compare()
