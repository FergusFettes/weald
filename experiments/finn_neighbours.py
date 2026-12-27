"""Building. Does freeing taller neighbours' light repay their trunk area?"""
import os
import runpy
import sys
from tempfile import TemporaryDirectory

import numpy as np

selection = runpy.run_path("experiments/finn_release.py")["selection"]


def area(n, d):
    return (n * np.pi * (d / 200) ** 2).sum()


def compare(late, end, early, diam):
    """Separate growth on shared stems from changes in survival."""
    common = np.minimum(late, early)
    growth = area(common, diam) - area(common, end)
    saved = area(early - common, diam)
    lost = area(late - common, end)
    change = area(early, diam) - area(late, end)
    np.testing.assert_allclose(change, growth + saved - lost, atol=1e-10)
    return growth, saved, lost, change


def trial(seed, path):
    sys.argv = ["bench_box/finn_control.py", str(seed)]
    os.environ.update(YEARS="13", DEATHS="", ALSO="{}", RATES="{}", FINN_SLOTS=path)
    bench = runpy.run_path(sys.argv[0])
    with np.load(path) as data:
        n, d, live, end = (data[k] for k in ("n", "d", "live", "end"))
    target = n.sum() - (1336 - 1249)  # net stem loss, finn_release.yaml
    preset = area(live, end) - area(n, d)
    # The median and whole-tree cuts need equal stems in every living slot.
    np.testing.assert_allclose(live[live > 0], live.max())
    # Keep trees farthest from the median.
    distance = np.abs(end - np.median(end[live > 0]))
    for name, rank in (("small", end), ("middle", distance), ("large", -end)):
        keep = selection(live, rank, target)
        cut = keep < live / 2
        late = np.where(cut, 0, live)
        initial = bench["initial"]
        state = initial | {"n": initial["n"] * ~cut}
        for year in range(13):
            state, _, _ = bench["r"].run(range(year, year + 1), state=state, seed=seed)
        early, diam = bench["slots"](state)
        cost = area(live - late, end)
        values = (n.sum() - late.sum(), n.sum() - early.sum(), preset, cost,
                  *compare(late, end, early, diam), area(early, diam) - area(n, d))
        print([seed, name, *(round(float(x), 4) for x in values)], flush=True)


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        for seed in (1, 2, 3):
            trial(seed, folder + "/slots.npz")
