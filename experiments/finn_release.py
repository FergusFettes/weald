"""Building. Give the remaining pines all thirteen years to respond."""
import os
import runpy
import sys
from tempfile import TemporaryDirectory

import numpy as np


def selection(live, end, target):
    """Keep the largest final diameters, splitting the last weight for arithmetic."""
    order = end.argsort(axis=None, kind="stable")[::-1]
    weights = live.ravel()[order]
    if not 0 < target <= weights.sum():
        raise ValueError("target outside surviving stand")
    keep = np.zeros_like(live)
    keep.flat[order] = np.clip(target - (weights.cumsum() - weights), 0, weights)
    return keep


def trial(seed, path):
    # Run the unchanged preset first and reuse its compiled model.
    sys.argv = ["bench_box/finn_control.py", str(seed)]
    os.environ.update(YEARS="13", DEATHS="", ALSO="{}", RATES="{}", FINN_SLOTS=path)
    bench = runpy.run_path(sys.argv[0])
    with np.load(path) as data:
        n, d, live, end = (data[k] for k in ("n", "d", "live", "end"))
    target = n.sum() - (1336 - 1249)  # pooled net loss, finn_scale.yaml
    keep = selection(live, end, target)
    np.testing.assert_allclose(keep.sum(), target)
    # Round to whole trees for the replay. Leave natural deaths in place.
    cut = (live > 0) & (keep < live / 2)
    initial = bench["initial"]
    state = initial | {"n": initial["n"] * ~cut}
    for year in range(13):
        state, _, _ = bench["r"].run(range(year, year + 1), state=state, seed=seed)
    early, diam = bench["slots"](state)
    late = np.where(cut, 0, live)
    np.testing.assert_array_equal(early, late)

    def area(weights, diameter):
        return (weights * np.pi * (diameter / 200) ** 2).sum()

    start = area(n, d)
    preset = area(live, end)
    best = area(keep, end)
    release = area(early, diam) - area(late, end)
    return [seed, *(round(float(x), 4) for x in (
        n.sum() - early.sum(), preset - start, best - preset, best - start,
        release, area(early, diam) - start,
    ))]


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        for seed in (1, 2, 3):
            print(trial(seed, folder + "/slots.npz"), flush=True)
