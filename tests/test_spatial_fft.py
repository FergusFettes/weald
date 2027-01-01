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


def test_birds_carry_a_share_of_oak_out_to_their_hop_and_rooks_only_onto_open_ground():
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.taxa.library import load

    lib = load("british15").subset(["birch", "oak", "beech"])
    g = SyntheticGround.landform("island", n=12, cell_m=1000.0)
    kw = dict(lib=lib, dispersal="two_dt", support_m=12000.0, seed_rain=0.0, n_bins=6, bin_move="mean")
    off = runner("bins", g, **kw).model
    on = runner("bins", g, bird_carry="high", **kw).model
    jays = runner("bins", g, bird_carry="high", rook_oak=False, **kw).model
    local = runner("bins", g, bird_carry="high", rook_oak=False, jay_beech=False, **kw).model
    np.testing.assert_array_equal(local.K[:2], jays.K[:2])
    np.testing.assert_array_equal(local.K[2], off.K[2])
    assert not np.array_equal(local.K[2], jays.K[2])
    assert jays.K_rook is None and np.isclose(jays.K[1].sum(), 1.0)
    assert np.allclose(jays.K[1] * (1 - on.rook_share[1]), on.K[1])
    assert not np.array_equal(jays.K[1], off.K[1])
    assert np.array_equal(off.K[0], on.K[0])  # birch: no birds
    R = on.radius
    yy, xx = np.mgrid[-R : R + 1, -R : R + 1] * float(g.grid.cell_m)
    far = np.hypot(yy, xx) >= 1000
    assert on.K[1][far].sum() > off.K[1][far].sum() + 0.04  # jays carry 10 % to 0.2-1.2 km, rooks 10 % apart
    assert np.isclose(on.K[1].sum() + on.rook_share[1], 1.0) and on.rook_share[0] == 0
    assert np.isclose(on.K_rook[1].sum(), 1.0) and on.K_rook[1][np.hypot(yy, xx) < 900].sum() < 0.05


def test_rooks_take_hazel_only_by_name():
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.taxa.library import load

    g = SyntheticGround.landform("island", n=12, cell_m=1000.0)
    kw = dict(lib=load("british15").subset(["birch", "hazel", "oak"]), dispersal="two_dt", support_m=12000.0, seed_rain=0.0, n_bins=6, bin_move="mean", bird_carry="high")
    off, on = (runner("bins", g, rook_hazel=v, **kw).model for v in (False, True))
    np.testing.assert_allclose(off.rook_share, [0, 0, 0.1], rtol=1e-6)
    np.testing.assert_allclose(on.rook_share, [0, 0.1, 0.1], rtol=1e-6)
    hazel_only = runner("bins", g, rook_hazel=True, rook_oak=False, **kw).model
    np.testing.assert_allclose(hazel_only.rook_share, [0, 0.1, 0], rtol=1e-6)
    assert np.array_equal(off.K[2], on.K[2]) and np.isclose(on.K[1].sum(), 0.9)


def test_a_run_with_birds_steps_alike_compact_or_not():
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.taxa.library import load

    lib = load("british15").subset(["birch", "oak", "hazel"])
    g = SyntheticGround.landform("island", n=10, cell_m=1000.0)
    out = []
    for compact in (False, True):
        r = runner("bins", g, lib=lib, dispersal="two_dt", support_m=12000.0, seed_rain=1.0, n_bins=6, bin_move="mean",
                   number="whole", compact=compact, bird_carry="high", nutcracker=True)
        st, raw, _ = r.run(range(25), seed=2)
        out.append(np.asarray(raw))
    assert out[0][..., 0].sum() > 0
    np.testing.assert_allclose(out[1], out[0], rtol=1e-9, atol=1e-9)
