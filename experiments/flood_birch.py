"""Building #11. uv run python experiments/flood_birch.py [--small] > birch.csv"""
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
    days = [30, 31] if small else [0, 12, 23, *range(24, 39), 60]
    months = [0] if small else [0, 1, 3, 6]
    g = Banks(Grid(len(months), len(days), 100.), classes=(RIPARIAN,), site_fraction=np.ones(1),
              precip=750., class_overrides={"scour": 0., "flood_days": np.array(days, float)[:, None]})
    g.depth = np.full((len(months), 12), 0.5)
    for i, m in enumerate(months):
        g.depth[i, WET_SEASON[0]:WET_SEASON[0]+m] = 0.1
    lib = load("british15+riparian")
    w = csv.writer(sys.stdout)
    w.writerow(["wet_days", "downy", "seed", "months", "days", "stems", "ba", *lib.names])
    for wet in (["direct"] if small else ["direct", "trial_entry"]):
        for share in ([None, 0.5] if small else [None, 0., 0.5, 1.]):
            r = runner("bins", g, lib=lib, seed_rain=1., disturbance="none",
                       flood_limits="fnr_checked", wet_days=wet, flood_downy_share=share)
            for seed in ([1] if small else [1, 2, 3]):
                _, raw, area = r.run(range(20 if small else 100), seed=seed)
                assert np.all(area == 10000) and np.isfinite(raw).all()
                for i, m in enumerate(months):
                    for j, d in enumerate(days):
                        stems, ba = raw[-1, i, j, 0, :, :2].T
                        shares = ba / ba.sum() if ba.sum() else np.full_like(ba, np.nan)
                        w.writerow([wet, share, seed, m, d, stems.sum(), ba.sum(), *shares])


if __name__ == "__main__":
    run("--small" in sys.argv)
