"""Building #29. Count trunk area added as surviving stems cross diameter bins."""
import sys

import jax.numpy as jnp
import numpy as np
from joint_drought import drought, tell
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


if __name__ == "__main__":
    if sys.argv[1:] in (["pilot"], ["grow"]):
        grow(sys.argv[1] == "pilot", joint=True, drought=drought, meter=meter)
    elif len(sys.argv) == 3 and sys.argv[1] == "tell":
        tell(sys.argv[2])
