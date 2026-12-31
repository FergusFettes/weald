"""Building #11. uv run python experiments/flood_oak.py [--small] > oak.csv. Runs at 243eeb7: oak_flood_band is gone since."""
import csv
import sys

import numpy as np
from flood_floor import Banks

from weald.bench.agreement import RIPARIAN
from weald.bench.common import runner
from weald.ground.contract import Grid
from weald.processes.rates import WET_SEASON
from weald.taxa.library import load


def run(small):
    days = [97, 98] if small else [0, 12, 40, 90, 97, 98, 105, 120, 121, 135, 149, 150, 181]
    months = [0] if small else [0, 1, 3, 6]
    g = Banks(Grid(len(months), len(days), 100.), classes=(RIPARIAN,), site_fraction=np.ones(1),
              precip=750., class_overrides={"scour": 0., "flood_days": np.array(days, float)[:, None]})
    g.depth = np.full((len(months), 12), 0.5)
    for i, m in enumerate(months):
        g.depth[i, WET_SEASON[0]:WET_SEASON[0]+m] = 0.1
    lib = load("british15+riparian")
    w = csv.writer(sys.stdout)
    w.writerow(["limits", "band", "seed", "months", "days", "stems", "ba", *lib.names])
    for limits in (["fnr_checked"] if small else ["library", "fnr_checked"]):
        for band in (False, True):
            r = runner("bins", g, lib=lib, seed_rain=1., disturbance="none",
                       flood_limits=limits, oak_flood_band=band)
            for seed in ([1] if small else [1, 2, 3]):
                _, raw, area = r.run(range(20 if small else 100), seed=seed)
                assert np.all(area == 10000) and np.isfinite(raw).all()
                for i, m in enumerate(months):
                    for j, d in enumerate(days):
                        stems, ba = raw[-1, i, j, 0, :, :2].T
                        shares = ba / ba.sum() if ba.sum() else np.full_like(ba, np.nan)
                        w.writerow([limits, band, seed, m, d, stems.sum(), ba.sum(), *shares])


if __name__ == "__main__":
    run("--small" in sys.argv)
