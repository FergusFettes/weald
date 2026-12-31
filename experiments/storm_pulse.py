"""Rebuild the Breckland weather input for stands_cell from the open box of #37."""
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


if __name__ == "__main__":
    weather(Path(sys.argv[1]), sys.argv[2])
