"""The slow-growth count belongs to stems: empty bins hold none, and it moves with stems between bins."""

import jax.numpy as jnp
import numpy as np
import pytest

from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround

DRY = {"t_mean": 13.0, "precip": 400.0, "soil_depth": 0.3}


@pytest.mark.parametrize("rep", ["bins", "individuals"])
def test_empty_years_leave_no_history(rep):
    run = runner(rep, SyntheticGround.sites([DRY], patches=2), seed_rain=0.0, number="expected"
                 if rep == "bins" else "whole", disturbance_interval=None)
    out = []
    for wait in (0, 10):
        st = run.init_state(0)
        if wait:
            st, _, _ = run.run(range(0, wait), state=st)
            assert float(np.asarray(st["slow"]).max()) == 0.0
        st, _ = run.plant(st, "oak", 800.0)
        st, _, _ = run.run(range(wait, wait + 3), state=st, seed=1)
        out.append(float(np.asarray(st["n"]).sum()))
    if rep == "bins":
        assert out[0] == pytest.approx(out[1])


def test_count_moves_with_stems():
    run = runner("bins", SyntheticGround.sites([{}]), number="expected")
    m = run.model
    K = m.cfg.n_bins
    n = jnp.zeros((1, 1, m.C, m.T, K)).at[0, 0, 1, 0, 3].set(10.0)
    slow = jnp.zeros_like(n).at[0, 0, 1, 0, 3].set(4.0)
    g = jnp.full(n.shape, m.dh)  # every stem moves up one bin
    n2, slow2 = m._advect(n, g, jnp.zeros((1, 1), jnp.uint32), jnp.uint32(0), jnp.uint32(0), slow=slow)
    k = int(np.argmax(np.asarray(n2[0, 0, 1, 0])))
    assert k > 3 and float(slow2[0, 0, 1, 0, k]) == pytest.approx(4.0)
    assert float(slow2[0, 0, 1, 0, 3]) == 0.0 or float(n2[0, 0, 1, 0, 3]) > 0


def test_full_stand_shares_slots_across_taxa():
    run = runner("individuals", SyntheticGround.sites([{}]))
    m = run.model
    st = run.init_state(0)
    st = st | {"n": jnp.zeros_like(st["n"]).at[..., 10:].set(1.0)}  # 10 free slots per stand
    rec = jnp.zeros(st["n"].shape[:-1] + (m.T,)).at[..., 0].set(100.0).at[..., m.T - 1].set(300.0)
    for u in (0.0, 0.5, 0.99):
        _, placed = m._place(st, rec, jnp.full(st["n"].shape[:-1], u))
        first, last = np.asarray(placed[..., 0]), np.asarray(placed[..., m.T - 1])
        assert np.all(first + last == 10) and np.all((first >= 2) & (first <= 3))
