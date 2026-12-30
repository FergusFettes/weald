"""Building #11. Seven flooded years after a century on drained banks."""
import csv
import sys

import numpy as np
from flood_floor import Banks

from weald.bench.agreement import RIPARIAN
from weald.bench.common import runner
from weald.ground.contract import Grid
from weald.processes.rates import WET_SEASON
from weald.taxa.library import load


class RaisedWater(Banks):
    def forcing(self, years):
        f = super().forcing(years)
        grown = np.array(years)[:, None, None, None] >= self.start
        f["water_depth"] = np.where(grown[..., None], f["water_depth"], 0.5)
        f["flood_days"] = np.where(grown, f["flood_days"], 0.)
        return f


def run(small):
    days = [0, 98] if small else [0, 12, 40, 60, 98, 120, 181, 191, 270, 365]
    months = [0] if small else [0, 1, 3, 6]
    g = RaisedWater(Grid(len(months), len(days), 100.), classes=(RIPARIAN,), site_fraction=np.ones(1),
                    precip=750., class_overrides={"scour": 0., "flood_days": np.array(days)[:, None]})
    g.start = 10 if small else 100
    g.depth = np.full((len(months), 12), 0.5)
    for i, n in enumerate(months):
        g.depth[i, WET_SEASON[0]:WET_SEASON[0]+n] = 0.1
    lib = load("british15+riparian")
    writer = csv.writer(sys.stdout)
    writer.writerow(["arm", "seed", "year", "months", "days", "stems", "area", *lib.names])
    starts = {}
    for arm in ("months", "flood_square"):
        r = runner("bins", g, lib=lib, seed_rain=1., disturbance="none", wet_ramp=arm)
        for seed in ([1] if small else [1, 2, 3]):
            _, raw, area = r.run(range(g.start + 7), seed=seed)
            assert np.all(area == 10000) and np.isfinite(raw).all()
            initial = np.asarray(raw[g.start-1])
            np.testing.assert_array_equal(starts.setdefault(seed, initial), initial)
            for year in (0, 1, 7):
                for i, n in enumerate(months):
                    for j, d in enumerate(days):
                        stems, ba = raw[g.start+year-1, i, j, 0, :, :2].T
                        shares = ba / ba.sum() if ba.sum() else np.full_like(ba, np.nan)
                        writer.writerow([arm, seed, year, n, d, stems.sum(), ba.sum(), *shares])


if __name__ == "__main__":
    run("--small" in sys.argv)
