"""Synthetic checks for gross growth and paired shock errors."""
import numpy as np


def test_increment(monkeypatch):
    monkeypatch.syspath_prepend("experiments")
    from joint_gain import increment

    # One stem moves from 5 to 10 cm, another stays at 5 cm.
    n = np.array([2, 0]).reshape(1, 1, 1, 1, 2)
    gain = increment(n, np.ones_like(n), np.array([5, 10]))
    np.testing.assert_allclose(gain, [[np.pi * 75 / 40000]], rtol=1e-6)


def test_productivity(monkeypatch):
    monkeypatch.syspath_prepend("experiments")
    from joint_gain import productivity

    gain = np.ones((2, 2, 9, 1, 1))
    gain[:, :, 7] = 0
    gain[1, :, 8, 0, 0] = [0, 2]
    ratio, full, delta = productivity(gain)
    np.testing.assert_array_equal(full[0, 0, :, 0], [1, 1, 2, 1, 2, 1, 2, 0, 0, 0, 0, 0, 1, -1, -1])
    np.testing.assert_array_equal(delta[1, :, 14, 0], [-1, 1])
    np.testing.assert_array_equal(ratio[1, 11:, 0], [0, 1, 0, .5])
    gain[1, 0, 7] = 1
    assert np.isinf(productivity(gain)[0][1, 11, 0])
