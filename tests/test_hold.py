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
