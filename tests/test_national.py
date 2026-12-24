import numpy as np

from weald.run.national import blocks, exppow, fftconv, logsech


def test_kernels_integrate_to_one():
    r = np.logspace(-3, 8, 200001)
    for f, ab in ((logsech, (19.709, 0.5853)), (exppow, (49.997, 1.3989)), (exppow, (0.5602, 0.4289))):
        assert abs(np.trapezoid(2 * np.pi * r * f(r, *ab), r) - 1) < 2e-3


def test_fftconv_matches_direct():
    rng = np.random.default_rng(0)
    P, K = rng.random((9, 7)), rng.random((5, 5))
    want = np.zeros_like(P)
    for y in range(9):
        for x in range(7):
            for a in range(-2, 3):
                for b in range(-2, 3):
                    if 0 <= y - a < 9 and 0 <= x - b < 7:
                        want[y, x] += P[y - a, x - b] * K[a + 2, b + 2]
    assert np.allclose(fftconv(P, K), want)


def test_blocks_skip_sea():
    land = np.zeros((10, 10), bool)
    land[1, 1] = land[8, 8] = True
    assert [(b.y0, b.x0, b.ny, b.nx) for b in blocks(10, 10, 4, 4, land)] == [(0, 0, 4, 4), (8, 8, 2, 2)]


def test_fft_disperse_matches_shift():
    import jax.numpy as jnp

    from weald.core.spatial import disperse, kernels

    K, _ = kernels("two_dt", np.array([30.0, 300.0]), 1000.0, 12000.0)
    P = jnp.asarray(np.random.default_rng(1).random((2, 40, 30, 2)) * 1e6)
    for edges in ("closed", "wrapped"):
        a, b = disperse(P, K, edges), disperse(P, K, edges, "fft")
        assert np.allclose(a, b, rtol=1e-6, atol=1e-6 * float(P.max()))


def test_compact_copy_round_trips_a_state():
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.run.national import compact_get, compact_put

    g = SyntheticGround.sites([{}, {"wetness": 0.5}], patches=4)
    st, _, _ = runner("bins", g, n_bins=10, dtype="float32", seed_rain=1.0).run(range(30))
    c = compact_get(st)
    assert {"h", "n"} <= c["led"] and len(c["idx"]) < np.prod(c["lead"])
    back = compact_put(c)
    assert all(np.array_equal(np.asarray(st[k]), np.asarray(back[k])) for k in st)


def test_pack_round_trips_a_host_state():
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.run.national import pack, unpack

    g = SyntheticGround.sites([{}, {"wetness": 0.5}], patches=4)
    st, _, _ = runner("bins", g, n_bins=10, dtype="float32", seed_rain=1.0).run(range(30))
    host = {k: np.asarray(v) for k, v in st.items()}
    back = unpack(pack(host))
    assert all(np.array_equal(host[k], back[k]) for k in host) and pack(pack(host)) is not None


def test_a_loss_lies_on_a_land_cell_that_lost_the_tree():
    from weald.run.events import square_events

    ca0 = np.zeros((100, 100, 1)); ca0[:, :, 0] = 0.5
    ca1 = ca0.copy(); ca1[:, 60:, 0] = 0.0  # the east loses it all: 60-99 drowned, nothing remains to hold the square
    ca1[:, :60, 0] = 0.0
    land1 = np.zeros((100, 100), bool); land1[:, :70] = True
    rows = square_events([(200, ca0, np.ones((100, 100), bool)), (100, ca1, land1)], ["oak"], 0.0, 100_000.0)
    gone = [r for r in rows if r["kind"] == "Tree gone"][0]
    col = int(gone["east"] // 1000)
    assert land1[0, col] and col < 70


def test_far_seed_needs_its_rate():
    import pytest

    from weald.run.national import National
    with pytest.raises(ValueError, match="far_q"):
        National(lambda b: None, 4, 4, 4, 4, np.ones((4, 4), bool), far="logsech")
