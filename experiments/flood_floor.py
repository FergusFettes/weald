"""Building #11. uv run python experiments/flood_floor.py > banks.csv (add --small for smoke)."""
import csv
import sys

import numpy as np

from weald.bench.agreement import RIPARIAN
from weald.bench.common import runner
from weald.ground.contract import Grid
from weald.ground.synthetic import SyntheticGround
from weald.processes.rates import WET_SEASON
from weald.taxa.library import load


class Banks(SyntheticGround):
    def forcing(self, years):
        f = super().forcing(years)
        f["water_depth"] = np.broadcast_to(self.depth[:, None, None, :], f["site_fraction"].shape + (12,))
        return f


def run(small, trial=False, separate=False):
    days = [0, 12] if small else [0, 5, 12, 20, 21, 40, 60, 98, 121, 181, 191]
    if trial and not small:
        days.insert(days.index(121), 120)
    months = [0] if small else [0, 1, 6]
    if separate:
        months = [1] if small else list(range(7))
        days = [98, 120] if small else days
    g = Banks(Grid(len(months), len(days), 100.), classes=(RIPARIAN,), site_fraction=np.ones(1),
              precip=750., class_overrides={"scour": 0.})
    g.depth = np.full((len(months), 12), 0.5)
    for i, n in enumerate(months):
        g.depth[i, WET_SEASON[0]:WET_SEASON[0]+n] = 0.1
    lib = load("british15+riparian")
    writer = csv.writer(sys.stdout)
    writer.writerow(["arm", "seed", "saturated_months", "days", "stems", "ba", *lib.names])
    arms = ("dry", "limits", "floor", "legacy", "elm90", "elm150")
    if trial:
        arms = ("dry", "limits", "floor", "trial", "sat", "both")
    if separate:
        arms = ("limits", "trial", "sat", "both", "sat_entry", "joint")
    for arm in arms:
        wet_days = "direct_any" if arm in ("sat", "both") else "direct"
        if arm in ("sat_entry", "joint"):
            wet_days = "trial_entry"
        g.class_overrides["flood_days"] = 0. if arm == "dry" else np.array(days)[:, None]
        r = runner("bins", g, lib=lib, seed_rain=1., disturbance="none",
                   flood_entry=arm in ("trial", "both", "joint"), wet_days=wet_days,
                   wet_rule="weald" if arm == "legacy" else "limits", flood_floor=20. if arm == "floor" else 0.)
        params = r.params.copy()
        if arm.startswith("elm"):  # ends of british15 elm's secondhand FNR class
            limit = np.array(params["flood_lim"])
            limit[lib.names.index("elm")] = float(arm[3:])
            params["flood_lim"] = limit
        for seed in ([1] if small else [1, 2, 3]):
            _, raw, area = r.run(range(10 if small else 100), seed=seed, params=params)
            assert np.all(area == 10000) and np.isfinite(raw).all()
            for i, d in enumerate(months):
                for j, f in enumerate(days):
                    stems, ba = raw[-1, i, j, 0, :, :2].T
                    shares = ba / ba.sum() if ba.sum() else np.full_like(ba, np.nan)
                    writer.writerow([arm, seed, d, f, stems.sum(), ba.sum(), *shares])


if __name__ == "__main__":
    run("--small" in sys.argv)
