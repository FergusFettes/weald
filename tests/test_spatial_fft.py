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


def test_directed_bird_caching_guards_mass_conservation_and_open_ground_concentration():
    import pytest

    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.taxa.library import load

    lib = load("british15").subset(["birch", "oak", "beech", "hazel"])
    g = SyntheticGround.landform("island", n=8, cell_m=250.0)
    kw = dict(lib=lib, dispersal="two_dt", support_m=4000.0, seed_rain=0.0, n_bins=6, bin_move="mean")

    with pytest.raises(ValueError, match="bird_target"):
        runner("bins", g, bird_carry="high", bird_target="bogus", **kw)
    with pytest.raises(ValueError, match="bird_carry"):
        runner("bins", g, bird_carry="off", bird_target="light", **kw)
    with pytest.raises(ValueError, match="tiled"):
        runner("bins", g, bird_carry="high", bird_target="light", tiles=(2, 2), **kw)

    # Kernel + jay + rook shares sum to 1 for every taxon, including with nutcracker and rook_hazel.
    for target in ("light", "open"):
        for jb, ro, rh, nc in ((True, True, False, False), (False, False, False, False), (True, True, True, True)):
            m = runner("bins", g, bird_carry="high", bird_target=target, jay_beech=jb, rook_oak=ro, rook_hazel=rh, nutcracker=nc,
                       **(kw | {"support_m": 6500.0})).model
            tot = m.K.sum((1, 2)) + (np.asarray(m.jay_share) if m.K_jay is not None else 0.0) + (
                np.asarray(m.rook_share) if m.K_rook is not None else 0.0
            )
            np.testing.assert_allclose(tot, 1.0, rtol=1e-12, atol=1e-12)
            if not jb:
                assert float(m.jay_share[2]) == 0.0
            # Rooks take their tenth of oak first, jays a tenth of the rest.
            np.testing.assert_allclose(float(m.jay_share[1]), 0.09 if ro else 0.1, rtol=1e-6)
            np.testing.assert_allclose(m.K[1].sum(), 0.81 if ro else 0.9, rtol=1e-6)

    # Uniform floor light matches uniform dispersal on land stands, even with sea cells and closed edges.
    for edges in ("wrapped", "wrapped_y", "closed"):
        for method in ("shift", "fft"):
            u = runner("bins", g, bird_carry="high", rook_oak=False, jay_beech=False, edges=edges, disperse_method=method, **kw).model
            d_light = runner("bins", g, bird_carry="high", rook_oak=False, jay_beech=False, bird_target="light", edges=edges, disperse_method=method, **kw).model
            d_open = runner("bins", g, bird_carry="high", rook_oak=False, jay_beech=False, bird_target="open", edges=edges, disperse_method=method, **kw).model
            st = u.init_state((8, 8), g.forcing(range(1))["site_fraction"][0])
            area = u.stand_area(st["frac"])
            seeds = jnp.zeros((8, 8, u.C, u.T)).at[3:5, 3:5, 0, 1].set(1e6)
            floor_unif = jnp.full((8, 8, u.C), 0.25)
            land = (1 - u.treeless)[None, None, :, None]
            ref = u.seed_density(seeds, area) * land
            for m in (d_light, d_open):
                dark = m.directed_bird_density(seeds, m.jay_share, m.K_jay, jnp.zeros_like(floor_unif), area)
                np.testing.assert_array_equal(np.asarray(dark), 0.0)
                got = (m.seed_density(seeds, area) + m.directed_bird_density(seeds, m.jay_share, m.K_jay, floor_unif, area)) * land
                np.testing.assert_allclose(np.asarray(got), np.asarray(ref), rtol=1e-5, atol=1e-6)

            # Heterogeneous floor: dark wood (0.04) with one bright gap (1.0) at (3, 5) — within 200-1200 m of (3, 3).
            floor_gap = jnp.full((8, 8, u.C), 0.04).at[3, 5, :].set(1.0)
            land_cell = ((1 - u.treeless) * area).sum(-1, keepdims=True) / u.cell_area
            reach_land = np.asarray(disperse(land_cell, d_light.K_jay[:1], edges, method))[..., 0]
            expected_total = float((np.asarray(seeds.sum(-2)) * np.asarray(d_light.jay_share) * reach_land[..., None]).sum())
            gap_vals = []
            for m in (d_light, d_open):
                jb_dens = np.asarray(m.directed_bird_density(seeds, m.jay_share, m.K_jay, floor_gap, area))
                # Exact conservation across reachable land stands.
                assert np.isclose((jb_dens * np.asarray(area)[..., None]).sum(), expected_total, rtol=1e-4)
                # Zero seed on treeless stands.
                if np.any(np.asarray(m.treeless) > 0):
                    assert jb_dens[..., np.asarray(m.treeless) > 0, :].max() == 0.0
                gap_vals.append(float(jb_dens[3, 5, 0, 1]))
            # Concentration increases monotonically: uniform < light < open.
            unif_jay = float(np.asarray(disperse(seeds.sum(-2) * d_light.jay_share, d_light.K_jay, edges, method) / u.cell_area)[3, 5, 1])
            assert unif_jay * 2.0 < gap_vals[0] < gap_vals[1]


def test_directed_bird_caching_compact_equivalence_and_national_guard():
    from dataclasses import replace

    import pytest

    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.run.national import National
    from weald.taxa.library import load

    lib = load("british15").subset(["birch", "oak", "beech"])
    g = SyntheticGround.landform("island", n=8, cell_m=500.0)
    for target in ("light", "open"):
        out = []
        for compact in (False, True):
            r = runner("bins", g, lib=lib, dispersal="two_dt", support_m=5000.0, seed_rain=1.0, n_bins=6, bin_move="mean",
                       number="whole", compact=compact, bird_carry="high", bird_target=target, jay_beech=False)
            _, raw, _ = r.run(range(20), seed=3)
            out.append(np.asarray(raw))
        assert out[0][..., 0].sum() > 0
        np.testing.assert_allclose(out[1], out[0], rtol=1e-6, atol=1e-6)

    g4 = SyntheticGround.landform("island", n=4, cell_m=1000.0)

    def part(b):
        sl = (slice(b.y0, b.y0 + b.ny), slice(b.x0, b.x0 + b.nx))
        grid = replace(g4.grid, ny=b.ny, nx=b.nx, y0=b.y0, x0=b.x0, land=np.ones((b.ny, b.nx), bool))
        return type("P", (), {"grid": grid, "classes": g4.classes, "seed_near": None,
                              "static": staticmethod(lambda: {k: v[sl] for k, v in g4.static().items()}),
                              "forcing": staticmethod(lambda yrs: {k: v[(slice(None),) + sl] if v.ndim > 2 else v for k, v in g4.forcing(yrs).items()}),
                              "accept": staticmethod(lambda *a: None)})()

    with pytest.raises(ValueError, match="bird_target"):
        National(lambda b: runner("bins", part(b), lib=lib, seed_rain=1.0, chunk=5, dtype="float32", dispersal="two_dt",
                                  support_m=3000.0, bird_carry="high", bird_target="light"),
                 4, 4, 2, 4, np.ones((4, 4), bool), far=None)
