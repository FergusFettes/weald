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


def test_frames_keep_each_chunks_mean_and_last_year_and_change_nothing_else():
    g = SyntheticGround.sites([{"t_mean": 9.0, "precip": 850}], patches=2)
    a = runner("bins", g)
    b = runner("bins", g)
    b.frames = True
    sa, ra, _ = a.run(range(0, 30))
    sb, rb, _ = b.run(range(0, 30))
    assert rb.shape[0] == 6
    np.testing.assert_allclose(rb[1::2], ra[9::10], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(rb[0::2], ra.reshape((3, 10) + ra.shape[1:]).mean(1), rtol=1e-10, atol=1e-12)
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


def test_ground_that_moves_at_a_chunks_start_is_stepped_whole_for_one_year_only_and_gives_the_same_trees():
    """Each year's own ground, not held: one compiled step serves every layout, and stepping all stands every year answers alike."""
    g = SyntheticGround.sites([{"t_mean": 9.0, "precip": 850}, {"t_mean": 7.0, "precip": 1100}], patches=3)
    parts = [(1.0, 0.0), (0.7, 0.3), (0.6, 0.4)]

    def share(y):
        out = np.zeros(g.grid.shape + (5,))
        out[..., 1], out[..., 2] = parts[min(y // 10, 2)]
        return out

    g.fraction_schedule = share
    a, b = runner("bins", g, compact=False), runner("bins", g)
    b.padded, whole = True, []
    step = b._scan
    b._scan = lambda st, f, years, *x: whole.append(len(years)) or step(st, f, years, *x)
    sa, ra, _ = a.run(range(0, 30))
    sb, rb, _ = b.run(range(0, 30))
    assert whole == [1, 1]
    assert next(iter(b._scan_c.values()))._cache_size() == 2  # ten years, and the nine after a first that moved
    np.testing.assert_allclose(rb, ra, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(np.asarray(sb["n"]), np.asarray(sa["n"]), rtol=1e-9, atol=1e-10)


def test_padded_single_trees_on_ground_that_moves_are_the_same_trees():
    g = SyntheticGround.sites([{"t_mean": 9.0, "precip": 850}], patches=3, cell_m=1000.0)

    def share(y):
        out = np.zeros(g.grid.shape + (5,))
        out[..., 1], out[..., 2] = [(0.8, 0.2), (0.6, 0.4)][y >= 10]
        return out

    g.fraction_schedule = share
    got = []
    for padded in (False, True):
        r = runner("individuals", g, patch_m2=900.0, vigour_sd=0.1, seed_rain=1.0, compact=padded)
        r.padded = padded
        got.append(r.run(range(0, 20), seed=2)[:2])
    (a, ra), (b, rb) = got
    assert (np.asarray(a["n"]) > 0).sum() > 20
    np.testing.assert_allclose(rb, ra, rtol=1e-9, atol=1e-10)
    for k in ("n", "h", "slow", "vig", "frac"):
        np.testing.assert_allclose(np.asarray(b[k]), np.asarray(a[k]), rtol=1e-9, atol=1e-10, err_msg=k)


def test_single_trees_on_patches_follow_a_bog_that_gains_ground_bare_and_tell_trees_lost_with_ground_as_flood_deaths():
    import pytest
    from weald.core.model import RAW
    g = SyntheticGround.sites([{"t_mean": 9.0, "precip": 850}], patches=2, cell_m=1000.0)
    one, two = np.zeros(g.grid.shape + (5,)), np.zeros(g.grid.shape + (5,))
    one[..., 1], one[..., 2] = 0.8, 0.2
    two[..., 1], two[..., 2] = 0.6, 0.4
    g.fraction_schedule = lambda y: one if y < 10 else two
    r = runner("individuals", g, patch_m2=900.0, seed_rain=0.0)
    st0 = r.init_state(0)
    st0, _ = r.plant(st0, "oak", np.where(np.asarray(st0["frac"]) > 0, 200.0, 0.0), 12.0)
    st, raw, _ = r.run(range(0, 10), state=st0)
    st, raw2, _ = r.run(range(10, 11), state=st)
    assert np.asarray(st["frac"])[..., 2] == pytest.approx(0.4)
    n = np.asarray(st["n"])
    assert not ((n > 0) & (n < 1)).any()  # whole trees leave by chance: no slivers
    S, F, D = RAW.index("stems"), RAW.index("flood"), RAW.index("deaths")
    was, now = np.asarray(raw)[-1][..., S].sum(-1), np.asarray(raw2)[-1][..., S].sum(-1)  # (..., C)
    assert now[..., 2].sum() == pytest.approx(was[..., 2].sum(), rel=0.1)  # the bog's new ground comes in bare
    assert now[..., 1].sum() == pytest.approx(0.75 * was[..., 1].sum(), rel=0.05)  # the dry class loses a quarter of its ground
    flood = np.asarray(raw2)[-1][..., F].sum()
    assert flood == pytest.approx(0.25 * was[..., 1].sum(), rel=0.05)
    assert np.asarray(raw2)[-1][..., D].sum() >= flood
    g2 = SyntheticGround.sites([{"t_mean": 9.0, "precip": 850}], patches=2)
    g2.fraction_schedule = g.fraction_schedule
    with pytest.raises(ValueError, match="without patch_m2"):
        runner("individuals", g2).run(range(0, 12))


def test_frames_weigh_each_year_once_when_classes_move_at_a_chunks_start():
    g = SyntheticGround.sites([{"t_mean": 9.0, "precip": 850}], patches=2)
    two = np.zeros(g.grid.shape + (5,))
    two[..., 1], two[..., 2] = 0.7, 0.3
    one = np.zeros(g.grid.shape + (5,))
    one[..., 1] = 1.0
    g.fraction_schedule = lambda y: one if y < 10 else two
    a = runner("bins", g, seed_rain=1.0)
    b = runner("bins", g, seed_rain=1.0)
    b.padded, b.frames = True, True  # the first year of the turning chunk is stepped apart
    _, ra, _ = a.run(range(0, 30))
    _, rb, _ = b.run(range(0, 30))
    assert rb.shape[0] == 6
    np.testing.assert_allclose(rb[0::2], ra.reshape((3, 10) + ra.shape[1:]).mean(1), rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(rb[1::2], ra[9::10], rtol=1e-9, atol=1e-10)
