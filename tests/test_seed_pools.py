"""Seed accounting on two separate strips."""
import numpy as np


def test_seed_pools(monkeypatch):
    monkeypatch.syspath_prepend("experiments")
    from seed_pools import land, pool, ring

    k = np.zeros((3, 3, 3))
    k[0, 1, 1] = k[1, 0, 2] = k[2, 2, 0] = 1
    paths = ring(k, 3)
    crop = np.zeros((2, 3, 1, 3))
    crop[0, 2, 0] = [8, 4, 3]
    crop[1, 0, 0] = [0, 0, 7]
    full = np.asarray(land(crop, pool(np.arange(3), paths)))
    np.testing.assert_array_equal(full[0, :, 0], [[0, 4, 0], [0, 0, 3], [8, 0, 0]])
    pooled = np.asarray(land(crop, pool(np.array([1, 1, 2]), paths)))
    np.testing.assert_array_equal(pooled[0, :, 0], [[3, 3, 0], [0, 0, 3], [3, 3, 0]])
    np.testing.assert_array_equal(pooled[1], full[1])
    np.testing.assert_array_equal(pooled.sum((1, 2, 3)), [15, 7])


def test_full_ring_matches_wrapped_dispersal(monkeypatch):
    monkeypatch.syspath_prepend("experiments")
    from seed_pools import land, pool, ring

    from weald.core.spatial import disperse

    rng = np.random.default_rng(29)
    k = rng.random((2, 7, 7))
    k /= k.sum((1, 2), keepdims=True)
    crop = rng.random((2, 3, 1, 2))
    expected = disperse(crop.swapaxes(1, 2), k, "wrapped").swapaxes(1, 2)
    np.testing.assert_allclose(land(crop, pool(np.arange(2), ring(k, 3))), expected)


def test_outside_seed_stops_at_100(monkeypatch):
    monkeypatch.syspath_prepend("experiments")
    from kinds import stands
    from seed_pools import connect

    from weald.taxa.library import load

    r = stands(load("british15"), np.ones((1, 15), bool), 3, compact=False)
    years = range(99, 102)
    before = r.ground.forcing(years)["seed_in"]
    assert (before > 0).all()
    connect(r)
    after = r.ground.forcing(years)["seed_in"]
    np.testing.assert_array_equal(after[0], before[0])
    np.testing.assert_array_equal(after[1:], 0)
