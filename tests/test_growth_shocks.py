"""Synthetic forks with two kinds."""
from runpy import run_path

import jax.numpy as jnp
import numpy as np


def test_remove_keeps_other_kind_and_parent(monkeypatch):
    monkeypatch.syspath_prepend("experiments")
    remove = run_path("experiments/growth_shocks.py")["remove"]
    n = jnp.ones((1, 3, 1, 2, 4))
    state = dict(n=n, h=n, slow=n[..., None], soil=1, frac=1)
    cut = remove(state, 1)
    for key in ("n", "h", "slow"):
        np.testing.assert_array_equal(state[key], 1)
        np.testing.assert_array_equal(cut[key][:, :, :, 0], 1)
        np.testing.assert_array_equal(cut[key][:, :, :, 1], 0)


def test_shock_effects_and_empty_wood(monkeypatch):
    monkeypatch.syspath_prepend("experiments")
    score = run_path("experiments/growth_shocks.py")["score"]
    v = np.ones((2, 1, 1, 7, 1, 2, 2))
    v[1, :, :, 1:3] *= 2
    v[1, :, :, 3:5] *= 2
    v[0, :, :, 5:] = 0
    v[1, :, :, 5:] = 1.5
    errors, *_ = score(v)
    assert not errors[0].any()
    assert not errors[1, :, 7:9].any()
    np.testing.assert_array_equal(errors[1, 0, 5, 0], [np.inf, np.inf, 1])
    np.testing.assert_array_equal(errors[1, 0, 9, 0], [.5, .5, 1])
