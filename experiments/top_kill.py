"""Building. One shock in year 20, paired with identical weather, seedlings and starts."""
import csv
import os
import sys

import jax
import numpy as np

from weald.bench.common import runner
from weald.core.model import RAW
from weald.ground.synthetic import SyntheticGround
from weald.taxa.library import load

KINDS = ("pine", "oak", "birch", "hazel")
# 72 planted per 900 m2, with equal numbers of each broadleaf.
ROWS = [(pine, fire, gust) for pine in (18, 36, 54)
        for fire, gust in ((0, 0), (100, 0), (500, 0), (3000, 0), (0, 45), (0, 60), (0, 75))]
SHOCK = 20


class Shock(SyntheticGround):
    def forcing(self, years):
        when = (np.asarray(years) == SHOCK)[:, None, None]
        shape = (len(years),) + self.grid.shape
        fire, gust = [np.broadcast_to(when * np.asarray(x)[None, :, None], shape).astype(float)
                      for x in zip(*[row[1:] for row in self.rows])]
        return super().forcing(years) | {"fire_intensity": fire, "burned": (fire > 0).astype(float), "gust": gust}


def run(trial):
    print(jax.devices(), file=sys.stderr)
    rows = [ROWS[i] for i in (7, 10, 13)] if trial else ROWS
    g = Shock.sites([{"t_mean": 9.5, "precip": 800}] * len(rows), patches=2 if trial else 64)
    g.rows = rows
    pine = np.broadcast_to(np.array(rows)[:, :1], g.grid.shape)
    writer = csv.writer(sys.stdout)
    writer.writerow(["mode", "seed", "pine_start", "fire", "gust", "year", "kind",
                     "stems", "ba", "recruits", "burnt", "felled"])
    for mode in ("off", "split", "all"):
        r = runner("bins", g, lib=load("british15").subset(list(KINDS)), observe="row",
                   growth_state="diameter", resprout="stump", top_kill=mode, disturbance="storm+fire",
                   storm_rule="quine", seed_rain=0.1)
        for seed in range(1, 2 if trial else 4):
            state = r.init_state()
            for kind, height in zip(KINDS, (12., 10., 12., 5.)):
                state, _ = r.plant(state, kind, pine if kind == "pine" else (72-pine)/3, height, seed=seed)
            times = (-1, 0, 1) if trial else (-1, 0, 1, 10, 30, 100, 200)
            _, raw, area = r.run(range(SHOCK + times[-1] + 1), state=state, seed=seed)
            assert np.isfinite(raw).all() and (area > 0).all()
            for t in times:
                for i, row in enumerate(rows):
                    for j, kind in enumerate(r.lib.names):
                        values = raw[SHOCK+t, i, j] * 10000 / area[SHOCK+t, i]
                        writer.writerow([mode, seed, *row, t, kind, *[values[RAW.index(k)] for k in
                                         ("stems", "ba", "recruits", "burnt", "felled")]])
            sys.stdout.flush()


if __name__ == "__main__":
    run("--trial" in sys.argv)
