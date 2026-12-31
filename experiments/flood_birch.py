"""Building #11. uv run python experiments/flood_birch.py [--small] > birch.csv. Runs at 243eeb7: flood_downy_share is gone since."""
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


def paired():
    """Mean paired changes across each seven-day interval. Keep every seed and kind."""
    rows = csv.reader(sys.stdin)
    fields = next(rows)[5:]
    data = {(wet, share, int(seed), int(m), int(d)): np.array(x, float)
            for wet, share, seed, m, d, *x in rows}
    assert len(data) == 2 * 4 * 3 * 4 * 19
    for (wet, _share, seed, m, d), x in data.items():
        if d <= 23 or d > 37 or m == 6 or (wet == "direct" and m):
            np.testing.assert_array_equal(x, data[wet, "", seed, m, d])
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["wet_days", "downy", "months", "first_day", "seed", *fields])
    for wet in ("direct", "trial_entry"):
        for share in ("0.0", "0.5", "1.0"):
            for m in ([0] if wet == "direct" else [0, 1, 3]):
                for start in (24, 31):
                    for seed in (1, 2, 3):
                        delta = np.mean([data[wet, share, seed, m, d] - data[wet, "", seed, m, d]
                                         for d in range(start, start + 7)], axis=0)
                        delta[2:] *= 100
                        writer.writerow([wet, share, m, start, seed, *delta.round(3)])


if __name__ == "__main__":
    if "--paired" in sys.argv:
        paired()
    else:
        run("--small" in sys.argv)
