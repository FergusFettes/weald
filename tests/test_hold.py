import numpy as np

from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround


def test_hold_reads_the_ground_once_a_chunk_and_matches_a_ground_that_does_not_change():
    g = SyntheticGround.sites([{"t_mean": 9.0, "precip": 850}, {"t_mean": 6.0, "precip": 1200, "wetness": 0.8}], patches=2)
    a = runner("bins", g)
    b = runner("bins", g)
    b.hold = True
    calls = []
    read = g.forcing
    g.forcing = lambda years: calls.append(len(years)) or read(years)
    _, ra, _ = a.run(range(0, 30))
    calls.clear()
    _, rb, _ = b.run(range(0, 30))
    assert set(calls) == {1} and len(calls) <= 4  # three chunks, and the start state
    if np.allclose(read(range(0, 30))["tas"], read(range(0, 1))["tas"][:1]):
        np.testing.assert_allclose(rb, ra, rtol=1e-10, atol=1e-12)
    else:
        assert np.isfinite(rb).all() and rb.shape == ra.shape


def test_frames_keep_each_chunks_last_year_and_change_nothing_else():
    g = SyntheticGround.sites([{"t_mean": 9.0, "precip": 850}], patches=2)
    a = runner("bins", g)
    b = runner("bins", g)
    b.frames = True
    sa, ra, _ = a.run(range(0, 30))
    sb, rb, _ = b.run(range(0, 30))
    assert rb.shape[0] == 3
    np.testing.assert_allclose(rb, ra[9::10], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(sb["n"]), np.asarray(sa["n"]), rtol=1e-12, atol=1e-12)


def test_held_ground_that_changes_class_at_a_chunk_still_steps_compact():
    g = SyntheticGround.sites([{"t_mean": 9.0, "precip": 850}], patches=2)
    two = np.zeros(g.grid.shape + (5,))
    two[..., 1], two[..., 2] = 0.7, 0.3
    one = np.zeros(g.grid.shape + (5,))
    one[..., 1] = 1.0
    g.fraction_schedule = lambda y: one if y < 10 else two
    a = runner("bins", g)
    b = runner("bins", g)
    b.hold = True
    _, ra, _ = a.run(range(0, 30))
    _, rb, _ = b.run(range(0, 30))
    assert len(b._scan_c) > 0
    np.testing.assert_allclose(rb[-1].sum(), ra[-1].sum(), rtol=0.05)


def test_padding_the_layout_changes_nothing():
    g = SyntheticGround.sites([{"t_mean": 9.0, "precip": 850}, {"t_mean": 7.0, "precip": 1100}], patches=3)
    two = np.zeros(g.grid.shape + (5,))
    two[..., 0], two[..., 1] = 0.4, 0.6
    g.site_fraction = two
    a, b = runner("bins", g), runner("bins", g)
    a.hold = b.hold = True
    a.bucket, b.bucket = 1, 7
    _, ra, _ = a.run(range(0, 20))
    _, rb, _ = b.run(range(0, 20))
    np.testing.assert_allclose(rb, ra, rtol=1e-12, atol=1e-12)
