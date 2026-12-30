"""Building #11. uv run python experiments/flood_bounds.py [--small] > bounds.csv"""
import csv
import sys

import numpy as np
from flood_fnr import REGIMES, VariableBanks

from weald.bench.agreement import RIPARIAN
from weald.bench.common import runner
from weald.ground.contract import Grid
from weald.processes.rates import WET_SEASON
from weald.taxa.library import load


def histories(seed, blocks):
    """Bound the sum of positive excess days for any fixed threshold, before clipping.

    With one peak fixed, spreading the rest evenly minimises this convex sum.
    Packing days into as few years as possible maximises it. Use the same
    permutation for both ends, so they share at least one peak in every block.
    """
    rng = np.random.default_rng(seed)
    mean, peak = np.array([row[1:] for row in REGIMES]).T
    n = 30
    rank = np.stack([rng.permutation(n) for _ in range(blocks)]).reshape(-1, 1)
    yield "steady", np.broadcast_to(mean, (len(rank), len(mean)))
    for name, days in (
        ("spread", np.where(rank == 0, peak, (n * mean - peak) / (n - 1))),
        ("packed", np.clip(n * mean - rank * peak, 0, peak)),
    ):
        for block in np.split(days, blocks):
            np.testing.assert_allclose(block.mean(0), mean)
            np.testing.assert_array_equal(block.max(0), peak)
        yield name, days


def run(small):
    seeds, blocks = ([1], 1) if small else ([1, 2, 3], 3)
    months = [0, 1, 3, 6]
    g = VariableBanks(Grid(len(months), len(REGIMES), 100.), classes=(RIPARIAN,),
                      site_fraction=np.ones(1), precip=750., class_overrides={"scour": 0.})
    g.depth = np.full((len(months), 12), 0.5)
    for i, m in enumerate(months):
        g.depth[i, WET_SEASON[0]:WET_SEASON[0]+m] = 0.1
    lib = load("british15+riparian")
    w = csv.writer(sys.stdout)
    w.writerow(["elm_days", "history", "shape", "seed", "months", "regime", "stems", "ba", *lib.names])
    g.series = next(histories(seeds[0], blocks))[1]  # ground contract checks year zero
    r = runner("bins", g, lib=lib, seed_rain=1., disturbance="none", flood_limits="fnr_checked")
    # Hold all neighbours at fnr_checked. The earlier flood_fnr sensitivity
    # bracket and the library value are counterfactuals for elm alone.
    for limits in (120., 3.5, 11., 23.5):
        params = r.params.copy()
        params["flood_lim"] = np.array(params["flood_lim"])
        params["flood_lim"][lib.names.index("elm")] = limits
        for history in seeds:
            for shape, series in histories(history, blocks):
                if shape == "steady" and history != seeds[0]:
                    continue
                g.series = series
                years = range(len(series))
                np.testing.assert_array_equal(r.forcing(years)["flood_days"][:, 0, :, 0], series)
                for seed in seeds:
                    _, raw, area = r.run(years, seed=seed, params=params)
                    assert np.all(area == 10000) and np.isfinite(raw).all()
                    for i, m in enumerate(months):
                        for j, (name, _, _) in enumerate(REGIMES):
                            stems, ba = raw[-1, i, j, 0, :, :2].T
                            shares = ba / ba.sum() if ba.sum() else np.full_like(ba, np.nan)
                            w.writerow([limits, history, shape, seed, m, name, stems.sum(), ba.sum(), *shares])


if __name__ == "__main__":
    run("--small" in sys.argv)
