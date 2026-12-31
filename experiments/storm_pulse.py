"""Rebuild the Breckland weather input for stands_cell from the open box of #37."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from lake_district_sun import SITES, fetch_centre_swings, load_box_climate, river_lines


def weather(folder, output):
    import wold

    bounds, centre = SITES["breckland"]
    ground = wold.MapGround(str(folder / "natural"), bounds, rivers=river_lines(folder, True))
    clim = load_box_climate(folder, ground.squares)
    cache = folder / "breck.csv"
    if not cache.exists():
        raise FileNotFoundError(cache)
    swings = fetch_centre_swings(cache, centre)
    # One site at the box mean, the 40 years in order. stands_cell shifts by seed.
    series = {k: clim["k_" + k].mean(0) * swings[k] for k in ("pr", "pet")}
    series["tas"] = clim["k_tas"].mean(0) + swings["tas"]
    # Prior as in SyntheticGround, one metre of soil. Fixed table off.
    one = np.ones((1, 1))
    places = wold.Places(["lowland"], ["mid_slope"], one, one, one, 0 * one, np.array([["loam"]]))
    engine = wold.Engine(places, ["simple"], ["off"], ["off"])
    growing, annual = [], []
    for i in range(-len(series["tas"]), len(series["tas"])):  # one cycle to fill the stores
        year = engine.year({k: a[i][None, None, :] for k, a in series.items()}, keep=True)
        if i >= 0:
            growing.append(year["index"].item())
            months = year["months"]
            annual.append(months["evap"].sum() / months["want"].sum())
    series.update(aet_pet_tm=np.array(growing), aet_pet_tm_all_months=np.array(annual))
    for k, v in series.items():
        print(k, v.shape, v.min(), v.mean(), v.max())
        assert np.isfinite(v).all()
    np.savez(output, **{k: v[None] for k, v in series.items()})


def score(folder, output):
    """Collect the unrounded 200-year marks from the pulled job summary."""
    rows = []
    for path in folder.glob("*.json"):
        for line in path.read_text().splitlines():
            if not line.startswith("{"):
                continue
            run = json.loads(line)
            kind = run["kind"]
            end = run["at"]["200"]
            area = end["ba_unrounded"]
            assert np.isfinite(area) and abs(end["ba_by_kind"][kind] - area) < 0.051
            passed = area < 56.5 if kind == "pine" else 30 <= area <= 41
            rows.append((kind, run["N"], run["rule"], round(run["spread"], 2), run["seed"],
                         round(area, 4), int(passed), end["stems_all_ha"], end["stems7_ha"], run["at"]["50"]["ba_ha"]))
    expected = {
        (kind, stands, rule + suffix, spread, seed)
        for kind in ("pine", "oak")
        for stands in (1, 4, 9)
        for seed in (1, 2, 3)
        for suffix in (("", "_winter") if kind == "oak" else ("",))
        for rule in ("gales", "gales_pulse")
        for spread in ((0.15,) if rule == "gales" else (0, 0.15, 0.18, 0.25))
    }
    assert len(rows) == len(expected) and {r[:5] for r in rows} == expected
    with output.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow("kind stands rule spread seed area200 passed stems200 stems7_200 area50".split())
        writer.writerows(sorted(rows))


if __name__ == "__main__":
    if sys.argv[1] == "score":
        score(Path(sys.argv[2]), Path(__file__).with_suffix(".csv"))
    else:
        weather(Path(sys.argv[1]), sys.argv[2])
