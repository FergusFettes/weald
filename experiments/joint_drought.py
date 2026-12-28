"""Building #29. Repeat the joint screen with a fourth fork."""
import sys

import numpy as np
from growth_shocks import score
from kinds import census
from seed_pools import grow


def schedule(climate):
    def scheduled(year):
        tas, rain, pet = climate(year)
        return tas, rain * .25 if year in (100, 101) else rain, pet
    return scheduled


def drought(r, state, seed, params):
    history = r.hist()
    climate = r.ground._climate
    try:
        r.ground._climate = schedule(climate)
        end, _, _ = r.run(range(100, 103), seed=seed, state=state, params=params)
        later, _, _ = r.run(range(103, 130), seed=seed, state=end, params=params)
        return [census(r, end), census(r, later)]
    finally:
        r.ground._climate = climate
        r.take_hist(history)


def tell(path):
    with np.load(path) as z:
        v, times, labels = z["values"], z["times"], z["labels"]
    assert v.shape == (29, 6, 10, 3, 15, 2)
    np.testing.assert_allclose(v[14], v[-1], atol=1e-12, rtol=0)
    assert (v[:, :, 0] == v[:1, :, 0]).all()
    # Reuse paired scoring with drought in the second event slot.
    ordinary = score(v[:, :, None, [7, 1, 2, 3, 4, 5, 6]])
    dry = score(v[:, :, None, [7, 1, 2, 3, 4, 8, 9]])
    cols = [5, 6, 9, 10]
    err = np.concatenate([ordinary[0], dry[0][:, :, cols]], axis=2)[:, 0]
    for method, first in (("trait", 1), ("response", 15)):
        ids = [0, *range(first, first+14)]
        counts = np.array([len(np.unique(labels[i])) for i in ids])
        np.testing.assert_array_equal(counts, np.arange(15, 0, -1))
        print(method, "patch-years/s", np.rint(9*320/times[ids, 1:].mean(1)))
        for name, readings in (("late", [0]), ("quiet", [1, 2]), ("browse", [3, 4, 7, 8]),
                               ("remove", cols), ("dry", range(11, 15)), ("all", range(15))):
            worst = err[ids][:, readings].max((1, 2, 3))
            print(name, counts[worst <= .10], worst.round(5))
        for count, i in zip(counts, ids):
            t, site, measure = np.unravel_index(err[i].argmax(), err[i].shape)
            _, stock, delta, distance = ordinary if t < 11 else dry
            reading = t if t < 11 else cols[t-11]
            idx = (i, slice(None), 0, reading, site)
            print(method, count, t, site, measure,
                  np.column_stack([stock[0, :, 0, reading, site], delta[idx], distance[idx]]).round(4))
    return err


if __name__ == "__main__":
    if sys.argv[1:] in (["pilot"], ["grow"]):
        grow(sys.argv[1] == "pilot", joint=True, drought=drought)
    elif len(sys.argv) == 3 and sys.argv[1] == "tell":
        tell(sys.argv[2])
    else:
        sys.exit("pilot | grow | tell joint_drought.npz")
