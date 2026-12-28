"""Paired stock and drought response arithmetic on two invented kinds."""
from runpy import run_path

import numpy as np


def test_drought_effect_subtracts_quiet_bias_before_absolute_error(monkeypatch):
    monkeypatch.syspath_prepend("experiments")
    scores = run_path("experiments/growth_drought.py")["scores"]
    v = np.full((2, 2, 1, 5, 1, 2, 2), 5.)
    # Full loses half of each kind. The candidate starts with two extra
    # stems and loses either four or six, all from the first kind.
    v[0, :, :, 3:] /= 2
    v[1, :, :, 1:3] = 6
    v[1, 0, :, 3:, :, 0] = 2
    v[1, 0, :, 3:, :, 1] = 6
    v[1, 1, :, 3:, :, 0] = 0
    v[1, 1, :, 3:, :, 1] = 6
    errors, _, changes, _ = scores(v)
    np.testing.assert_array_equal(changes[1, :, 0, 5, 0, 0], [1, -1])
    np.testing.assert_allclose(errors[1, 0, 5, 0], [.1, .1, .375])
    np.testing.assert_allclose(errors[1, 0, 3, 0], [.4, .4, .375])
    assert not errors[0].any()
