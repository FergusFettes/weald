"""Grouping by response on made-up stocks."""
import numpy as np


def test_response_units_and_pairing(monkeypatch):
    monkeypatch.syspath_prepend("experiments")
    from response_groups import features

    v = np.ones((2, 7, 3, 2, 2))
    v[1] *= 3
    v[1, 3, 0, 1, 0] += 2
    v[:, 6, 2, 0, 1] -= 1
    expected = np.zeros((2, 24))
    expected[1, 0] = .25
    expected[0, -1] = -.25
    np.testing.assert_array_equal(features(v), expected)


def test_merge_by_response_and_average_growth(monkeypatch):
    monkeypatch.syspath_prepend("experiments")
    from response_groups import response_rates

    rates = np.array([1., 2., 9.])
    two, one = response_rates(rates, np.array([[0.], [4.], [.1]]))
    np.testing.assert_array_equal(two, [5., 2., 5.])
    np.testing.assert_array_equal(one, [4., 4., 4.])
