"""dbh_growth past_cap against the default at the mesic probe and a dry British site (10 C, 550 mm, 1 m), individuals to equilibrium: BA, stems, the leading
taxon (last 100 years) and the share of stems and BA at the dbh cap (final state).

uv run python tools/probe_cap.py [--years 400] [--patches 16] [--seeds 1 2 3]"""

from __future__ import annotations

import argparse

import numpy as np

from weald.bench.common import PROBES, SEED_RAIN, runner
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.run.runner import RAW


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, default=400)
    ap.add_argument("--patches", type=int, default=16)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    a = ap.parse_args()
    names = ["mesic", "dry 10C 550mm 1m"]
    g = SyntheticGround.sites([PROBES["mesic"], {"t_mean": 10.0, "precip": 550, "soil_depth": 1.0}], patches=a.patches)
    for how in ("allometric", "past_cap"):
        run = runner("individuals", g, seed_rain=SEED_RAIN, observe="row", dbh_growth=how)
        p = run.model.live(run.params)
        res = {n: [] for n in names}
        for seed in a.seeds:
            st, raw, area = run.run(range(a.years), seed=seed)
            last = slice(a.years - 100, a.years)
            ar = area[last][..., None]  # row level: raw (yr, site, taxa, RAW), area (yr, site)
            ba = raw[last][..., RAW.index("ba")] / ar * 1e4
            stems = raw[last][..., RAW.index("stems")] / ar * 1e4
            h, n, pe, _ = run.model._elements(st, p)
            x = np.asarray((h - rates.H0) / (pe["h_max"] - rates.H0))
            b = np.asarray(n * rates.basal_area(h, pe))
            alive, cap = np.asarray(n) > 0, x >= rates.X_MAX
            for i, s in enumerate(names):
                res[s].append((ba[:, i].mean(0), stems[:, i].mean(0), (alive[i] & cap[i]).sum() / max(alive[i].sum(), 1),
                               b[i][cap[i]].sum() / max(b[i].sum(), 1e-12)))
        for s in names:
            r = res[s]
            bat = np.mean([x[0] for x in r], 0)
            lead = run.lib.names[int(bat.argmax())]
            print(f"{how:10} {s:16}  BA {bat.sum():5.1f} m2/ha  stems {np.mean([x[1].sum() for x in r]):6.0f}/ha  "
                  f"leader {lead} ({bat.max() / max(bat.sum(), 1e-12):.2f} of BA)  at the cap: stems {np.mean([x[2] for x in r]):.2f}, "
                  f"BA {np.mean([x[3] for x in r]):.2f}", flush=True)


if __name__ == "__main__":
    main()
