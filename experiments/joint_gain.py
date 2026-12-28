"""Building #29. Count trunk area added as surviving stems cross diameter bins."""
import sys

import jax.numpy as jnp
import numpy as np
from joint_drought import drought
from joint_drought import tell as stocks
from seed_pools import grow


def increment(before, after, diameter):
    return ((after - before) * jnp.pi * (diameter / 200)**2).sum((1, 2, 4))


def meter(r):
    m = r.model
    assert m.dbh_bins and not m.mean_bins
    advect, step, run = m._advect, m.step, r.run
    r.gains = []

    def measured(state, *args):
        if "gain" not in state:  # runner parameter checks trace a plain initial state
            return step(state, *args)
        # Capture the two sides of the one growth operation during JAX tracing.
        changes = []

        def counted(n, *a, **kw):
            result = advect(n, *a, **kw)
            changes.append(increment(n, result[0], m.d_bins))
            return result

        m._advect = counted
        try:
            end, obs = step({k: v for k, v in state.items() if k != "gain"}, *args)
        finally:
            m._advect = advect
        gain, = changes
        return end | {"gain": state["gain"] + gain}, obs

    def read(years, *, state, **kw):
        zero = jnp.zeros((r.grid.shape[0], m.T), dtype=state["n"].dtype)
        end, raw, area = run(years, state=state | {"gain": zero}, **kw)
        r.gains.append(np.asarray(end.pop("gain")) * 1e4 / (r.grid.shape[1] * 30**2))
        return end, raw, area

    m.step, r.run = measured, read


def productivity(gain):
    # The nine calls are quiet, browse, remove (3 then 27 years each),
    # quiet 200, drought (3 then 27). Align with joint_drought.tell.
    cumulative = gain.sum(-1).copy()
    cumulative[:, :, [1, 3, 5, 8]] += cumulative[:, :, [0, 2, 4, 7]]
    quiet = cumulative[:, :, :2]
    readings = np.concatenate([cumulative[:, :, [6, 0, 1, 2, 3, 4, 5]],
                               cumulative[:, :, 2:4] - quiet,
                               cumulative[:, :, 4:6] - quiet,
                               cumulative[:, :, 7:], cumulative[:, :, 7:] - quiet], axis=2)
    delta = readings - readings[:1]
    scale = readings[0].mean(0)
    scale[[7, 8, 9, 10, 13, 14]] = scale[[1, 2] * 3]
    error = abs(delta).mean(1)
    ratio = np.divide(error, scale, out=np.where(error > 0, np.inf, 0.), where=scale > 0)
    return ratio, readings, delta


def tell(path):
    stock = stocks(path).max(-1)
    with np.load(path) as z:
        gain = z["gain"]
    assert gain.shape == (29, 6, 9, 3, 15)
    assert np.isfinite(gain).all() and gain.min() >= 0
    np.testing.assert_allclose(gain[14], gain[-1], atol=1e-12, rtol=0)
    ratio, readings, delta = productivity(gain)
    combined = np.maximum(stock, ratio)
    for i, t in ((11, 11), (19, 5)):  # four trait drought, ten response removal
        full, miss = readings[0, :, t, 0], abs(delta[i, :, t, 0])
        print("mesic +3 omit each seed", i, (miss.sum()-miss)/(full.sum()-full))
    for method, first in (("trait", 1), ("response", 15)):
        ids = [0, *range(first, first+14)]
        for name, cols in (("quiet", [1, 2]), ("browse", [3, 4, 7, 8]),
                           ("remove", [5, 6, 9, 10]), ("dry", range(11, 15)),
                           ("short", range(1, 15)), ("late", [0])):
            for what, scores in (("stocks", stock), ("gain", ratio), ("both", combined)):
                worst = scores[ids][:, cols].max((1, 2))
                print(method, name, what, 15 - np.flatnonzero(worst <= .10), worst.round(5))
        for count, i in enumerate(ids):
            t, site = np.unravel_index(ratio[i, 1:].argmax(), ratio[i, 1:].shape)
            print(method, 15-count, "gain", t+1, site,
                  np.stack([readings[0, :, t+1, site], delta[i, :, t+1, site]]).round(5))


if __name__ == "__main__":
    if sys.argv[1:] in (["pilot"], ["grow"]):
        grow(sys.argv[1] == "pilot", joint=True, drought=drought, meter=meter)
    elif len(sys.argv) == 3 and sys.argv[1] == "tell":
        tell(sys.argv[2])
    else:
        sys.exit("pilot | grow | tell joint_gain.npz")
