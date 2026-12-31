"""Building #2. Compare poor_peat_entry (birch 0.5 vs 1.0) and seedling_wet='birch' at wet_slope_guess 0.1 and 0.3 on real peat."""

from pathlib import Path

import pandas as pd
from highland_map_report import STOCKS, check_stocks
from highland_sown import KEY

DEPTHS = (5, 10, 17, 25, 35)
ENTRIES = ("wg01_ppe05", "wg01_ppe10", "wg03_ppe05", "wg03_ppe10")
GROWTHS = ("preset", "birch")


def load():
    low = pd.read_csv(Path(__file__).with_name("highland_peat_low.csv"))
    high = pd.read_csv(Path(__file__).with_name("highland_peat_high.csv"))
    if not low["count"].eq("low").all() or not high["count"].eq("high").all():
        raise ValueError("unexpected count split")
    check_stocks(low, slots=3072)
    check_stocks(high, slots=6144)
    rows = pd.concat([low, high], ignore_index=True)
    keys = [*KEY, "entry", "growth"]
    expected = pd.MultiIndex.from_product(
        [(400, 1000), DEPTHS, ("high", "low"), (2, 4), (1, 4), (1, 2, 3), ENTRIES, GROWTHS],
        names=keys,
    )
    indexed = rows.set_index(keys).sort_index()
    pd.testing.assert_index_equal(indexed.index, expected.sort_values())
    if rows.area.eq(0).any():
        raise ValueError("unexpected empty wood")
    return rows, indexed


def report():
    rows, indexed = load()
    indexed = indexed.assign(pine_area=indexed.pine * indexed.area / 100, majority=indexed.pine.gt(50))
    print("peak low", rows[rows["count"].eq("low")].peak.max(), "of 3072")
    print("peak high", rows[rows["count"].eq("high")].peak.max(), "of 6144")
    print("max rowan %", rows.rowan.max())
    for year, group in indexed.groupby("year"):
        print(f"\n=== YEAR {year} ===")
        means = group.groupby(["entry", "growth"])[[*STOCKS, "pine_area"]].mean().round(2)
        maj = group.majority.groupby(["entry", "growth"]).sum().rename("maj_of_120")
        print(means.join(maj))
        print("\nMajorities of 24 by depth:")
        print(group.majority.groupby(["entry", "growth", "cm"]).sum().unstack("cm"))
        # Paired differences against each wg's real-peat preset (ppe=0.5, growth=preset)
        piv = group[[*STOCKS, "pine_area"]].unstack(["entry", "growth"])
        for wg in ("wg01", "wg03"):
            base_col = (f"{wg}_ppe05", "preset")
            print(f"\nPaired vs {wg} real-peat preset (seeds 1, 2, 3):")
            for label, col in [
                ("ppe_birch=1.0", (f"{wg}_ppe10", "preset")),
                ("seedling_wet=birch", (f"{wg}_ppe05", "birch")),
                ("both", (f"{wg}_ppe10", "birch")),
            ]:
                dp = piv["pine"][col] - piv["pine"][base_col]
                da = piv["pine_area"][col] - piv["pine_area"][base_col]
                ds = piv["stems"][col] - piv["stems"][base_col]
                dt = piv["area"][col] - piv["area"][base_col]
                print(
                    f"  {label:20s} all5  pine={dp.groupby('seed').mean().round(2).tolist()} "
                    f"pine_ba={da.groupby('seed').mean().round(2).tolist()} "
                    f"stems={ds.groupby('seed').mean().round(0).astype(int).tolist()} "
                    f"ba={dt.groupby('seed').mean().round(2).tolist()}"
                )
                for cm in DEPTHS:
                    d_cm = dp.xs(cm, level="cm").groupby("seed").mean().round(2).tolist()
                    print(f"    {cm:2d}cm: {d_cm}")
            # Effect of moving wg 0.1 -> 0.3 on real peat
        if True:
            dp_wg = piv["pine"][("wg03_ppe05", "preset")] - piv["pine"][("wg01_ppe05", "preset")]
            dt_wg = piv["area"][("wg03_ppe05", "preset")] - piv["area"][("wg01_ppe05", "preset")]
            print(
                f"\nPaired wg03 minus wg01 on real peat (ppe=0.5, preset): "
                f"all5 pine={dp_wg.groupby('seed').mean().round(2).tolist()} "
                f"ba={dt_wg.groupby('seed').mean().round(2).tolist()}"
            )
            for cm in DEPTHS:
                print(f"    {cm:2d}cm: pine={dp_wg.xs(cm, level='cm').groupby('seed').mean().round(2).tolist()} ba={dt_wg.xs(cm, level='cm').groupby('seed').mean().round(2).tolist()}")


if __name__ == "__main__":
    report()
