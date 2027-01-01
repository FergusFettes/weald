"""Run from the repo root with uv run python experiments/storm_spread.py.

For the old arm run this same script against 8c37ac2. That version accepts
the former boxes split. Each row ends with pairs of felled counts by seed.
"""
import runpy

import numpy as np

from weald.bench.common import boxes_runner, taxa
from weald.run.boxes import BOXES


def probe(rules=("gales_interior", "gales")):
    fixture = runpy.run_path("tests/test_boxes_preset.py")
    ground = fixture["_ground"]()
    for spread in (BOXES["storm_spread"], 0.0):
        for rule in rules:
            run = boxes_runner(
                ground, lib=taxa(fixture["NATIVES"]), young_end="low", seedling_end="hill",
                bog="thin", drought_slopes=ground.pet_form, light_even=True,
                changes={"storm_rule": rule, "storm_spread": spread},
            )
            state = run.init_state(0)
            live = np.asarray(state["frac"]) > 0
            state, _ = run.plant(state, "pine", 80 * live, 15.0, seed=1, year=0)
            for gust in ([45] if rule != "gales" else [45, 50, 60, 70, 80, 90]):
                counts = np.stack([np.asarray(run.blow(state, float(gust), seed=i)[1]).sum(-1)[live]
                                   for i in range(1, 13)])
                partial = np.count_nonzero((counts > 0) & (counts < 80))
                print(spread, rule, gust, partial, counts.mean()/80, counts.std()/80, counts.astype(int).tolist())


if __name__ == "__main__":
    probe()
