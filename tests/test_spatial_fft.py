import jax.numpy as jnp
import numpy as np

from weald.core.spatial import _even_size, disperse


def test_no_seed_of_one_kind_lands_as_another_at_any_size():
    assert [_even_size(n) for n in (177, 331, 332, 308)] == [180, 336, 336, 320]
    K = np.zeros((4, 7, 7))
    K[:, 3, 3], K[:, 3, 4], K[:, 4, 3] = 0.8, 0.1, 0.1
    for ny, nx in ((37, 21), (36, 20)):
        P = np.zeros((ny, nx, 4), "f4")
        P[..., 0] = np.random.default_rng(0).random((ny, nx)) * 1e3
        by_fft, by_shift = (np.asarray(disperse(jnp.asarray(P), K, "absorbing", m)) for m in ("fft", "shift"))
        assert by_fft[..., 1:].max() == 0
        np.testing.assert_allclose(by_fft, by_shift, rtol=1e-4, atol=1e-2)


def test_no_seed_lands_out_of_reach_of_every_source():
    y, x = np.mgrid[-4:5, -4:5]
    K = np.exp(-np.hypot(y, x))[None] / np.exp(-np.hypot(y, x)).sum()
    P = np.zeros((2, 60, 24, 1), "f4")
    P[0, 45:, :, 0], P[1, 50, 3, 0] = 1e3 * np.random.default_rng(1).random((15, 24)), 1e3
    for edges in ("absorbing", "wrapped", "wrapped_y"):
        by_fft, by_shift = (np.asarray(disperse(jnp.asarray(P), K, edges, m)) for m in ("fft", "shift"))
        assert ((by_fft > 0) <= (by_shift > 0)).all()
        np.testing.assert_allclose(by_fft, by_shift, rtol=1e-3, atol=1e-2)


def test_a_lone_young_trees_far_seed_lives_beside_a_full_wood():
    y, x = np.mgrid[-4:5, -4:5]
    K = ((1 + 1e4 * np.hypot(y, x) ** 2) ** -2.0)[None]
    K /= K.sum()
    P = np.zeros((60, 24, 1), "f4")
    P[45:], P[20, 12] = 1e9, 1e3  # a millionth of a full wood's seed
    by_fft, by_shift = (np.asarray(disperse(jnp.asarray(P), K, "absorbing", m)) for m in ("fft", "shift"))
    np.testing.assert_allclose(by_fft[16:25, 8:17], by_shift[16:25, 8:17], rtol=0.02, atol=1e-6)  # a millionth of one seed a square


def test_the_sum_compiled_with_64_bit_off_as_a_single_precision_step_runs_it():
    import jax

    y, x = np.mgrid[-4:5, -4:5]
    K = ((1 + 1e4 * np.hypot(y, x) ** 2) ** -2.0)[None]
    K /= K.sum()
    P = np.zeros((60, 24, 1), "f4")
    P[45:], P[20, 12] = 1e9, 1e3
    exact = np.asarray(disperse(jnp.asarray(P, jnp.float64), K, "absorbing", "shift"))
    with jax.enable_x64(False):
        got = np.asarray(jax.jit(lambda p: disperse(p, K, "absorbing", "fft"))(jnp.asarray(P)))
    assert got.dtype == np.float32
    assert ((got > 0) <= (exact > 0)).all()
    np.testing.assert_allclose(got[16:25, 8:17], exact[16:25, 8:17], rtol=0.02, atol=1e-6)
