"""Building. Compare the same pine slots across the two arms of finn_scale."""
import json
import os
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np


def grow(seed, table, path):
    env = dict(os.environ, YEARS="13", DEATHS="", ALSO="{}", RATES="{}", FINN_SLOTS=path)
    if table:
        env.update(DEATHS="growth_table", ALSO=json.dumps({"growth_mean": 10}),
                   RATES=json.dumps({"GROWTH_DEATH_SCALE": 0.75}))
    subprocess.run([sys.executable, "bench_box/finn_control.py", str(seed)], env=env, check=True)
    with np.load(path) as data:
        return dict(data)


def compare(a, b):
    for key in ("n", "d"):
        np.testing.assert_array_equal(a[key], b[key])
    n, d = a["n"], a["d"]
    for arm in (a, b):
        assert np.all((arm["live"] == 0) | (arm["live"] == n))
    both = np.minimum(a["live"], b["live"])
    lost, saved = a["live"] - both, b["live"] - both

    def area(diameter):
        return np.pi * (diameter / 200) ** 2

    start, preset, table = map(area, (d, a["end"], b["end"]))
    removed = (lost * preset).sum()
    retained = (saved * table).sum()
    growth = (both * (table - preset)).sum()
    delta = (b["live"] * table - a["live"] * preset).sum()
    np.testing.assert_allclose(growth + retained - removed, delta)

    # Optimistic arithmetic bound at the table's count. Hold preset growth
    # fixed and discard its smallest final stems first, allowing a partial weight.
    order = preset.argsort(axis=None)
    weights = a["live"].ravel()[order]
    drop = np.clip(lost.sum() - saved.sum() - (weights.cumsum() - weights), 0, weights)
    best = ((weights - drop) * preset.ravel()[order]).sum() - (n * start).sum()
    return [round(float(x), 3) for x in (
        lost.sum(), saved.sum(), (lost * d).sum() / lost.sum(), (both * d).sum() / both.sum(),
        removed, retained, growth, delta, best,
    )]


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        for seed in (1, 2, 3):
            a, b = [grow(seed, table, folder + "/trees.npz") for table in (False, True)]
            print([seed, *compare(a, b)], flush=True)
