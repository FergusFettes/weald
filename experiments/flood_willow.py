"""Building #11. Goat willow on steady banks and after a rise in water. Runs at 243eeb7: fnr_willow is gone since."""
import csv
import sys

import numpy as np
from flood_adults import RaisedWater

from weald.bench.agreement import RIPARIAN
from weald.bench.common import runner
from weald.ground.contract import Grid
from weald.processes.rates import WET_SEASON
from weald.taxa.library import load


def run(small, start, writer):
    days = [0, 30] if small else [0, 12, 25, 26, 30, 37, 38, 60, 98, 191]
    months = [0] if small else [0, 1, 3, 6]
    g = RaisedWater(Grid(len(months), len(days), 100.), classes=(RIPARIAN,), site_fraction=np.ones(1),
                    precip=750., class_overrides={"scour": 0., "flood_days": np.array(days)[:, None]})
    g.start = start
    g.depth = np.full((len(months), 12), 0.5)
    for i, n in enumerate(months):
        g.depth[i, WET_SEASON[0]:WET_SEASON[0]+n] = 0.1
    lib = load("british15+riparian")
    if not start:
        writer.writerow(["start", "arm", "seed", "year", "months", "days", "stems", "area", *lib.names])
    starts = {}
    for arm in ("fnr_checked", "fnr_willow"):
        r = runner("bins", g, lib=lib, seed_rain=1., disturbance="none", flood_limits=arm)
        for seed in ([1] if small else [1, 2, 3]):
            years = (0, 1, 7) if start else ((20,) if small else (20, 100))
            _, raw, area = r.run(range(g.start + years[-1]), seed=seed)
            assert np.all(area == 10000) and np.isfinite(raw).all()
            if start:
                initial = np.asarray(raw[g.start-1])
                np.testing.assert_array_equal(starts.setdefault(seed, initial), initial)
            for year in years:
                for i, n in enumerate(months):
                    for j, d in enumerate(days):
                        stems, ba = raw[g.start+year-1, i, j, 0, :, :2].T
                        shares = ba / ba.sum() if ba.sum() else np.full_like(ba, np.nan)
                        writer.writerow([start, arm, seed, year, n, d, stems.sum(), ba.sum(), *shares])


if __name__ == "__main__":
    small = "--small" in sys.argv
    writer = csv.writer(sys.stdout)
    run(small, 0, writer)
    if not small:
        for age in (20, 100):
            run(False, age, writer)
