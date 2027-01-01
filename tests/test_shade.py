import pytest
import math

import jax.numpy as jnp
import numpy as np

from weald.processes import rates
from weald.taxa.library import load


def test_saturating_light_keeps_full_light_growth_and_grows_in_shade():
    p = {"kla94": jnp.asarray([9.0, 1.0]), "k_light": jnp.asarray([1.0, 0.05]), "lc": jnp.asarray([0.5, 0.5])}
    drv = {"f_gdd": jnp.ones(2), "f_drought": jnp.ones(2), "f_wet": jnp.ones(2)}
    p |= {"r": jnp.ones(2), "h_max": jnp.full(2, 30.0)}
    _, r94 = rates.optimum_times_reduction(jnp.full(2, 2.0), jnp.ones(2), drv, p, "multiplicative", "forclim1994")
    _, rs = rates.optimum_times_reduction(jnp.full(2, 2.0), jnp.ones(2), drv, p, "multiplicative", "saturating")
    np.testing.assert_allclose(rs, r94)
    _, r94 = rates.optimum_times_reduction(jnp.full(2, 2.0), jnp.full(2, 0.05), drv, p, "multiplicative", "forclim1994")
    _, rs = rates.optimum_times_reduction(jnp.full(2, 2.0), jnp.full(2, 0.05), drv, p, "multiplicative", "saturating")
    assert float(r94[0]) == 0.0 and (rs > 0).all()


def test_shade_death_matches_petritan_at_five_and_near_nothing_at_fifteen():
    """Petritan 2007 p. 405, over three years: beech 32, ash 40, sycamore 57 % at 5 % light; 3, 8, 13 at 10 %."""
    h = lambda L: float(rates.shade_light(0.0, {"light": jnp.asarray(L)}, {}))
    assert 1 - math.exp(-3 * h(0.05)) == np.clip(1 - math.exp(-3 * h(0.05)), 0.32, 0.57)
    assert 1 - math.exp(-3 * h(0.10)) == np.clip(1 - math.exp(-3 * h(0.10)), 0.03, 0.13)
    assert h(0.15) < 0.02 and h(1.0) < 1e-9


@pytest.mark.parametrize("kind,three,ten", [("beech", (0.32, 0.03), (0.75, 0.10)), ("ash", (0.40, 0.08), (0.85, 0.20)),
                                            ("sycamore", (0.57, 0.13), (0.95, 0.40))])
def test_each_tree_s_curve_returns_both_spans_petritan_gives(kind, three, ten):
    """p. 405's three years are what SHADE_DEAD holds; p. 406's ten years are the check, to within 5 points."""
    h5, s = rates.SHADE_CURVES[kind]
    for L, a3, a10 in ((0.05, three[0], ten[0]), (0.10, three[1], ten[1])):
        hz = h5 * math.exp(-(L - rates.SHADE_L5) / s)
        assert 1 - math.exp(-3 * hz) == pytest.approx(a3, abs=0.01)
        assert 1 - math.exp(-10 * hz) == pytest.approx(a10, abs=0.05)


def test_k_on_full_lights_ruler_and_spans_for_kinds_without_a_curve():
    assert abs(rates.K_LIGHT["ash"][1]["fit"] - 0.73) < 0.01 and abs(rates.K_LIGHT["beech"][1]["fit"] - 0.047) < 0.002
    names, scores = ["hazel", "lime", "oak"], [3.53, 4.18, 2.59]
    lo, hi = rates.k_light_of(names, scores, "low"), rates.k_light_of(names, scores, "high")
    assert lo[0] == rates.K_LIGHT["oak"][1]["fit"] and hi[0] == rates.K_LIGHT["sycamore"][1]["fit"]
    assert lo[1] == rates.K_LIGHT["beech"][1]["fit"] and hi[1] == rates.K_LIGHT["sycamore"][1]["fit"]
    assert lo[2] == hi[2] == rates.K_LIGHT["oak"][1]["fit"]


def test_a_stool_reads_its_leaf_from_its_crown():
    import jax.numpy as jnp

    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.taxa.library import load

    lib = load("british15").subset(["hazel", "oak"])
    g = SyntheticGround.sites([{"t_mean": 9.0, "precip": 900}], patches=2)
    off = runner("bins", g, lib=lib).model
    on = runner("bins", g, lib=lib, leaf_crown=(("hazel", 23.5),)).model
    p_off, p_on = off.live(off.params0), on.live(on.params0)
    h = jnp.array([[6.0, 6.0]])
    pe = lambda p: {k: v[None, :] if jnp.ndim(v) == 1 else v for k, v in p.items()}  # noqa: E731
    la_on, la_off = rates.leaf_area(h, pe(p_on), p_on["fol94_a1"], p_on["fol94_a2"]), rates.leaf_area(h, pe(p_off), p_off["fol94_a1"], p_off["fol94_a2"])
    assert float(la_on[0, 1]) == float(la_off[0, 1])  # oak untouched
    ca = float(rates.crown_area(h, pe(p_on))[0, 0])
    c = min(ca, 17.0)
    want = 2 * 23.5 * 1.050 * np.exp(-1.411 + 1.160 * np.log(c)) * ca / c
    assert np.isclose(float(la_on[0, 0]), want) and float(la_on[0, 0]) > float(la_off[0, 0])


def test_leaf_stem_mends_only_lines_that_are_off_and_gives_the_measured_leaf():
    from weald.taxa.library import load

    lib = load("british15")
    m = rates.leaf_stem_mends(lib.names, np.asarray(lib.value("fol_c2")), np.asarray(lib.value("fol94_a1")), np.asarray(lib.value("fol94_a2")))
    assert set(m) == {"birch", "pine", "oak", "alder"}
    i = lib.names.index("pine")
    a1, a2 = m["pine"][:2]
    assert np.isclose(np.asarray(lib.value("fol_c2"))[i] * a1 * 20.0**a2 / 2, 1.010 * np.exp(-2.0650) * 20.0**1.7460)


@pytest.mark.parametrize("rep", ["bins", "individuals"])
@pytest.mark.parametrize("line", ["forrester2017_stand", "forrester2017_density"])
def test_leaf_by_stand_moves_pine_alone_and_gives_the_measured_line(rep, line):
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.taxa.library import load

    kw = dict(lib=load("british15").subset(["pine", "oak"]), canopy="forclim1994", light_even=True, growth_budget="light")
    off, on = (runner(rep, SyntheticGround.sites([{}], patches=1), leaf_stem=x, **kw).model for x in ("off", line))
    assert "leaf_ba" not in off.params0
    p_off, p_on = off.live(off.params0), on.live(on.params0)
    pe = lambda p: {k: (v[:, None] if rep == "bins" else v) for k, v in p.items()}  # noqa: E731
    h, area = jnp.array([15.0, 15.0]), jnp.array([1e4])
    n = jnp.array([[700.0, 200.0]])
    if rep == "bins":
        h, n = h[:, None], n[..., None]
    a, b = on._leaf94(h, n, pe(p_on), area), off._leaf94(h, n, pe(p_off), area)
    d = np.asarray(rates.stem_dbh(h, pe(p_on)))
    B = float((np.asarray(n) * np.pi * (d / 200) ** 2).sum())
    i = (0, 0, 0) if rep == "bins" else (0, 0)
    j = (0, 1, 0) if rep == "bins" else (0, 1)
    if line == "forrester2017_stand":
        expected = 1.0326 * np.exp(-0.9469 - 0.0536 * B) * d.ravel()[0] ** 1.8664
    else:
        expected = 1.0350 * np.exp(-3.8863) * d.ravel()[0] ** 1.9074 * 900 ** 0.1812
    assert np.isclose(float(a[i]) / 2, expected, rtol=1e-5)
    assert float(jnp.broadcast_to(a, n.shape)[j]) == float(jnp.broadcast_to(b, n.shape)[j])

    # In a mixture the stand factor changes pine's share of light relative to oak.
    h = jnp.broadcast_to(h, n.shape)
    g, light, floor = jnp.ones_like(h), jnp.ones_like(h), jnp.array([0.05])
    actual = on._budget({"frac": jnp.ones_like(area)}, {}, h, n, g, light, pe(p_on), floor, area)
    args = (h, n, g, light, pe(p_on), area.ndim, floor, area, rates.RSDS)
    np.testing.assert_allclose(actual, rates.light_budget(*args, leaf=a))
    assert not np.allclose(actual, rates.light_budget(*args))


@pytest.mark.parametrize("rep", ["bins", "individuals"])
def test_small_oaks_count_by_area_in_pine_density_only(rep):
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround

    model = runner(rep, SyntheticGround.sites([{}], patches=1), lib=load("british15").subset(["pine", "oak"]),
                   leaf_stem="forrester2017_density", leaf_density_full_cm=7.).model
    pe = model.live(model.params0)
    h = jnp.array([[15., 2.]])
    n = jnp.array([[100., 400.]])
    d = jnp.array([[14., 3.5]])
    if rep == "bins":
        pe = {k: v[:, None] for k, v in pe.items()}
        h, n, d = h[..., None], n[..., None], d[..., None]
    pe = pe | {"d0": d - rates.dbh(h, pe["h_max"])}
    leaf = model._leaf94(h, n, pe, jnp.array([1e4]))
    # 100 mature pines and 400 quarter-weight oaks. Oak's own leaf stays unchanged.
    expected = 2 * 1.0350 * np.exp(-3.8863) * 14 ** 1.9074 * 200 ** 0.1812
    assert np.isclose(float(leaf.ravel()[0]), expected, rtol=1e-5)
    ordinary = rates.leaf_area(h, pe, pe["fol94_a1"], pe["fol94_a2"])
    assert leaf.ravel()[1] == ordinary.ravel()[1]
    np.testing.assert_array_equal(rates.density_weight(jnp.array([0., 3.5, 7., 14.]), 7.), [0., .25, 1., 1.])


@pytest.mark.parametrize("line,diameter", [("off", 7.), ("forrester2017_density", -1.), ("forrester2017_density", np.nan)])
def test_density_weight_requires_density_line_and_valid_diameter(line, diameter):
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround

    with pytest.raises(ValueError, match="leaf_density_full_cm"):
        runner("individuals", SyntheticGround.sites([{}], patches=1), lib=load("british15").subset(["pine"]),
               leaf_stem=line, leaf_density_full_cm=diameter)


def test_leaf_density_counts_within_each_patch_and_handles_empty_ground():
    n = jnp.array([[70., 20.], [70., 20.], [0., 0.]])
    area = jnp.array([900., 1800., 0.])
    factors = rates.leaf_density_factor(jnp.array([0.1812, 0.]), n, area)
    np.testing.assert_allclose(factors[:, 0], np.array([1000., 500., 1.]) ** 0.1812, rtol=1e-6)
    np.testing.assert_array_equal(factors[:, 1], 1.)


def test_rows_ends_hold_for_fitted_trees_after_a_kind_without_a_curve():
    names, scores = ["hazel", "oak", "beech"], [3.53, 2.59, 4.56]
    lo = rates.k_light_of(names, scores, "rows_low")
    assert lo[1] == rates.K_LIGHT["oak"][1]["low"] and lo[2] == rates.K_LIGHT["beech"][1]["low"]


def test_light_budget_binds_in_a_crowd_and_not_in_the_open():
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.taxa.library import load

    r = runner("bins", SyntheticGround.sites([{}], patches=1), lib=load("british15").subset(["oak"]), growth_budget="light", light_even=True)
    p = r.model.live(r.params)
    p = {k: (v[None, :] if jnp.ndim(v) == 1 else v) for k, v in p.items()}
    h, g, L = jnp.array([[15.0]]), jnp.array([[0.3]]), jnp.array([[1.0]])
    open_ = rates.light_budget(h, jnp.array([[0.001]]), g, L, p, 1, jnp.array([0.9]), jnp.array([1e4]), rates.RSDS)
    crowd = rates.light_budget(h, jnp.array([[3000.0]]), g, L, p, 1, jnp.array([0.0]), jnp.array([1e4]), rates.RSDS)
    assert float(open_[0, 0]) == 1.0 and 0 < float(crowd[0, 0]) < 1


def test_light_budget_shares_by_shaded_leaf_under_forclim2009():
    """Under forclim2009 the budget shares caught light by the leaf each tree still holds (Didion 2009's
    ga1), not by its 1994 leaf: an overtopped tree that has shed leaf claims less, its tall neighbours more.
    Under forclim1994 the model's budget is the direct 1994-leaf one, unchanged."""
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.processes.registry import get
    from weald.taxa.library import load

    def scales(canopy):
        r = runner("individuals", SyntheticGround.sites([{}], patches=1), lib=load("british15").subset(["beech"]),
                   canopy=canopy, growth_budget="light", light_even=True, disturbance_interval=None)
        st = r.init_state(0)
        frac = np.asarray(st["frac"]).reshape(-1)
        stems = np.zeros(frac.size); stems[int(frac.argmax())] = 20.0
        st, _ = r.plant(st, "beech", stems.reshape((1, 1, -1)), 30.0)
        st, _ = r.plant(st, "beech", stems.reshape((1, 1, -1)), 10.0)
        m = r.model
        p = m.live(r.params)
        h, n, pe, _ = m._elements(st, p)
        area = m.stand_area(st["frac"])
        light_mid, floor = get("light", "layered_beer_lambert").fn(m._tau(st, h, st["n"], pe, area))
        L = m._light_at(light_mid, h)
        g = jnp.full_like(h, 0.3)
        model = np.asarray(m._budget(st, {}, h, st["n"], g, L, pe, floor, area))
        direct = np.asarray(rates.light_budget(h, st["n"], g, L, pe, st["frac"].ndim, floor, area, rates.RSDS))
        h, n = np.asarray(h), np.asarray(n)
        return model, direct, (n > 0) & (h > 20), (n > 0) & (h < 15)

    model, direct, tall, short = scales("forclim1994")
    np.testing.assert_allclose(model[tall | short], direct[tall | short])
    model, direct, tall, short = scales("forclim2009")
    assert 0 < model[tall].max() < 1 and 0 < model[short].max() < 1  # the budget binds, so shares show
    ratio = lambda s: float(s[short].mean() / s[tall].mean())
    assert float(model[short].mean()) < float(direct[short].mean())
    assert ratio(model) < 0.6 * ratio(direct)


def test_growth_table_death_falls_with_growth_and_is_nil_for_fast_trees():
    rows = rates.growth_death_rows(["oak"])
    p = {f"gd{i}": jnp.asarray(rows[:, i]) for i in range(6)} | {"mort_bg": jnp.asarray([0.01]), "gd_scale": jnp.asarray([1.0]), "gd_size": jnp.asarray([0.0])}
    hz = rates.growth_table(None, {"dd": jnp.array([0.0, 0.15, 0.6, 1.0]), "dbh": jnp.full(4, 20.0)}, p)
    assert float(hz[0]) > float(hz[1]) > 0 and float(hz[2]) == 0.0 and float(hz[3]) == 0.0
    assert abs(float(hz[1]) - (-np.log1p(-0.024) - 0.01)) < 1e-9


def test_light_budget_reads_sunshine_by_cell_alike_on_every_class():
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.taxa.library import load

    class Sunny(SyntheticGround):
        sun = None

        def forcing(self, years):
            f = super().forcing(years)
            return f if self.sun is None else f | {"rsds": np.full((len(years),) + self.grid.shape, self.sun)}

    def ba(sun):
        g = Sunny.sites([{}, {}], patches=3)
        g.sun = sun
        r = runner("bins", g, lib=load("british15").subset(["oak"]), seed_rain=50.0, growth_budget="light", light_even=True)
        from weald.core.model import RAW

        return float(np.asarray(r.run(range(30), seed=1)[1])[-1][..., RAW.index("ba")].sum())

    same, dull = ba(rates.RSDS), ba(2.0)
    assert abs(same - ba(None)) < 1e-9 * max(same, 1) and dull < same


def test_counted_seed_lets_in_one_young_tree_for_each_counted_handful_on_thin_seed():
    assert rates.seeds_per_tree(["oak", "beech"]).tolist() == [200.0, 200.0]
    with pytest.raises(ValueError, match="no seeds per tree"):
        rates.seeds_per_tree(["ash", "elm", "lime"])
    assert rates.seeds_per_tree(["oak"], (("oak", 700.0),)).tolist() == [700.0]
    assert rates.counted_crop(["oak", "ash", "beech"], [275.0, 700.0, 290.0]).tolist() == [13.0, 700.0, 145.0]


def test_counted_seed_runs_and_lets_trees_in():
    from weald.bench.common import runner
    from weald.core.model import RAW
    from weald.ground.synthetic import SyntheticGround
    from weald.taxa.library import load

    r = runner("bins", SyntheticGround.sites([{}], patches=2), lib=load("british15").subset(["oak", "birch"]), seed_rain=5.0,
               establishment="counted_seed")
    o = np.asarray(r.run(range(15), seed=1)[1])
    assert o[..., RAW.index("recruits")].sum() > 0


def test_counted_seed_refuses_a_kind_with_no_seeds_per_tree():
    import pytest

    with pytest.raises(ValueError, match="rowan"):
        rates.seeds_per_tree(["oak", "rowan"])
    assert rates.seeds_per_tree(["rowan"], (("rowan", 300.0),))[0] == 300.0


def test_elm_and_lime_enter_counted_only_at_an_end_of_their_printed_range():
    from weald.processes import rates
    with pytest.raises(ValueError):
        rates.seeds_per_tree(["elm", "oak"])
    assert rates.seeds_per_tree(["elm", "lime", "oak"], end="low").tolist() == [50.0, 50.0, 200.0]
    assert rates.seeds_per_tree(["elm", "lime"], (("lime", 7.0),), end="high").tolist() == [1100.0, 7.0]


def test_ash_is_counted_only_where_it_waits_for_light():
    assert rates.seeds_per_tree(["ash", "oak"], by_light=True).tolist() == [144.0, 200.0]
    assert rates.seeds_per_tree(["ash"], (("ash", 304.0),), by_light=True).tolist() == [304.0]
    with pytest.raises(ValueError):
        rates.seeds_per_tree(["ash"])
    assert abs(float(rates.score_bar(load("british15").subset(["ash"]).arrays(("shade_score",))["shade_score"])[0]) - 0.137) < 0.001


def todays_quotients(r):
    """((kind, crop / seeds a young tree), ...) of a counted_seed runner: counted_young named so is counted_seed."""
    from weald.processes import rates
    names = list(r.model.taxa)
    spt = rates.seeds_per_tree(names, r.cfg.seeds_per_tree, r.cfg.seeds_end, r.cfg.est_light == "score")
    return tuple((t, float(c) / float(s)) for t, c, s in zip(names, np.asarray(r.params["seed_m2"]), spt))


def _counted(**kw):
    from weald.bench.common import runner
    from weald.core.model import RAW
    from weald.ground.synthetic import SyntheticGround
    from weald.taxa.library import load
    g = SyntheticGround.sites([{}] * 3, patches=1, cell_m=30.0)
    r = runner("bins", g, lib=load("british15").subset(["birch", "oak", "elm", "hazel"]), seed_rain=1.0, n_bins=10, bin_move="mean",
               est_light="score", seeds_end="low", **kw)
    return r, np.asarray(r.run(range(80), seed=1)[1]), RAW


def test_counted_young_with_todays_quotients_is_counted_seed():
    r0, a, RAW = _counted(establishment="counted_seed")
    r, b, _ = _counted(establishment="counted_young", young_m2=todays_quotients(r0))
    np.testing.assert_allclose(b[..., :RAW.index("capped")], a[..., :RAW.index("capped")], rtol=1e-5, atol=1e-6)
    assert b[..., RAW.index("capped")].sum() > 0 and a[..., RAW.index("capped")].sum() > 0


def test_counted_young_entry_does_not_hang_on_the_crop(monkeypatch):
    from weald.bench.common import runner
    from weald.core.model import RAW
    from weald.ground.synthetic import SyntheticGround
    from weald.processes import rates
    from weald.taxa.library import load
    g = SyntheticGround.sites([{}] * 6, patches=1, cell_m=30.0)

    def young(crop):
        monkeypatch.setitem(rates.CROP_COUNTED, "oak", crop)
        r = runner("bins", g, lib=load("british15").subset(["oak"]), seed_rain=0.0, n_bins=10, bin_move="mean", number="expected",
                   est_light="score", establishment="counted_young", young_m2=(("oak", 0.002),), disturbance_interval=None)
        st, _ = r.plant(r.init_state(), "oak", np.full(g.grid.shape, 0.5), 20.0)
        return float(np.asarray(r.run(range(5), state=st, seed=1)[1])[..., RAW.index("recruits")].sum())

    a, b = young(13.0), young(26.0)
    assert a > 0 and abs(b / a - 1) < 0.02


def test_young_m2_needs_counted_young():
    import pytest
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    with pytest.raises(ValueError, match="young_m2"):
        runner("bins", SyntheticGround.sites([{}]), young_m2=(("oak", 0.05),))


def test_crops_replace_the_crop_and_must_name_kinds_here():
    import pytest
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.taxa.library import load
    lib = load("british15").subset(["elm", "hazel"])
    r = runner("bins", SyntheticGround.sites([{}]), lib=lib, establishment="counted_seed", est_light="score", seeds_end="low", crops=(("elm", 232.5),))
    assert np.asarray(r.model.params0["seed_m2"]).tolist() == [232.5, 7.0]
    with pytest.raises(ValueError, match="crops"):
        runner("bins", SyntheticGround.sites([{}]), lib=lib, crops=(("oak", 1.0),))


def test_one_room_is_shared_and_never_overfilled():
    from weald.core.model import RAW
    kw = dict(establishment="counted_young", young_m2=(("birch", 40.0), ("elm", 30.0), ("oak", 0.07), ("hazel", 0.007)))
    _, a, _ = _counted(**kw)
    _, b, _ = _counted(**kw, entry_room=0.05)
    ra, rb = a[..., RAW.index("recruits")], b[..., RAW.index("recruits")]
    assert rb[:5].sum() < ra[:5].sum()  # four kinds no longer fill 0.15 each
    area = 3 * 900.0
    assert rb.sum((1, 2, 3, 4)).max() <= 0.05 * area * 1.0001  # recruits a year never past the room


def test_one_room_in_shade_lets_in_the_same_share_whatever_its_size():
    from weald.bench.common import runner
    from weald.core.model import RAW
    from weald.ground.synthetic import SyntheticGround
    from weald.taxa.library import load
    g = SyntheticGround.sites([{}] * 4, patches=1, cell_m=30.0)

    def young(room):
        r = runner("bins", g, lib=load("british15").subset(["elm"]), seed_rain=0.0, n_bins=10, bin_move="mean", number="expected",
                   est_light="score", establishment="counted_young", young_m2=(("elm", 46.0),), entry_room=room, disturbance_interval=None)
        st, _ = r.plant(r.init_state(), "elm", np.full(g.grid.shape, 300 * 0.09), 20.0)
        raw = np.asarray(r.run(range(3), state=st, seed=1)[1])
        return float(raw[-1][..., RAW.index("recruits")].sum()) / (4 * 900.0) / room

    lo, hi = young(0.024), young(0.10)
    assert 0 < lo < 1 and abs(hi / lo - 1) < 0.05


def _stand(kinds, plant, young_m2, years=3, **kw):
    from weald.bench.common import runner
    from weald.core.model import RAW
    from weald.ground.synthetic import SyntheticGround
    from weald.taxa.library import load
    g = SyntheticGround.sites([{}] * 4, patches=1, cell_m=30.0)
    r = runner("bins", g, lib=load("british15").subset(kinds), seed_rain=0.0, n_bins=10, bin_move="mean", number="expected",
               est_light="score", establishment="counted_young", young_m2=young_m2, disturbance_interval=None, **kw)
    st = r.init_state()
    for k, (n, h) in plant.items():
        st, _ = r.plant(st, k, np.full(g.grid.shape, n * 0.09), h)
    raw = np.asarray(r.run(range(years), state=st, seed=1)[1])
    rec = raw[-1][..., RAW.index("recruits")].reshape(-1, len(kinds)).sum(0)
    return dict(zip(r.model.taxa, rec))


def test_elm_under_closed_elm_is_no_thicker_than_its_own_cap_at_the_same_ceiling():
    for q in (2.1, 46.0):
        own = _stand(["elm"], {"elm": (300, 20.0)}, (("elm", q),))["elm"]  # est_max 0.15
        assert _stand(["elm"], {"elm": (300, 20.0)}, (("elm", q),), entry_room=0.15)["elm"] <= own * 1.0001, q
    shares = [_stand(["elm"], {"elm": (300, 20.0)}, (("elm", 46.0),), years=1, entry_room=room)["elm"] / room for room in (0.03, 0.15, 0.4)]
    assert max(shares) / min(shares) < 1.05, shares  # a full room in shade lets in the same share whatever its size


def test_one_kind_alone_enters_at_a_room_of_0_15_as_under_its_own_cap_of_0_15():
    for q, plant in ((0.006, {"elm": (50, 20.0)}), (5.0, {"elm": (300, 20.0)})):  # elm's own est_max is 0.15
        own = _stand(["elm"], plant, (("elm", q),))["elm"]
        room = _stand(["elm"], plant, (("elm", q),), entry_room=0.15)["elm"]
        assert own > 0 and abs(room / own - 1) < 1e-5


def test_the_order_of_kinds_changes_nothing_in_one_room():
    plant = {"birch": (100, 12.0), "oak": (30, 18.0), "hazel": (100, 6.0)}
    ym = (("birch", 0.061), ("oak", 0.0003), ("hazel", 0.007))
    a = _stand(["birch", "oak", "hazel"], plant, ym, entry_room=0.15)
    b = _stand(["hazel", "birch", "oak"], plant, ym, entry_room=0.15)
    for k in a:
        assert abs(a[k] - b[k]) <= 1e-6 * max(abs(a[k]), 1.0), k


def _room(offer, light, room=0.15):
    import jax.numpy as jnp
    o, l_ = jnp.asarray(offer, float), jnp.asarray(light, float)
    li, lj = l_[:, None], l_[None, :]
    seen = jnp.where(li > 0, jnp.minimum(1.0, lj / jnp.where(li > 0, li, 1.0)), 0.0)
    E = seen @ o
    return np.asarray(jnp.where((E > 0) & (l_ > 0), room * -jnp.expm1(-E / room) * o / jnp.where(E > 0, E, 1.0) * l_, 0.0))


def test_birch_without_light_neither_gives_hazel_places_nor_keeps_it_out():
    for oh, ob in ((0.02, 0.2), (0.02, 2.0), (0.0005, 0.2), (0.0005, 2.0)):
        alone = _room([oh], [1.0])[0]
        assert _room([oh, ob], [1.0, 0.0])[0] == pytest.approx(alone, rel=1e-6)
        half = _room([oh, ob], [1.0, 0.5])[0]
        full = _room([oh, ob], [1.0, 1.0])[0]
        assert full < half < alone  # a kind with half the light, between the two


def test_the_room_never_gives_a_kind_more_than_alone_and_order_and_light_behave():
    rng = np.random.default_rng(0)
    for _ in range(2000):
        T = int(rng.integers(1, 8))
        o, l_ = 10 ** rng.uniform(-4, 1, T), rng.uniform(0, 1, T) * (rng.random(T) > 0.2)
        got = _room(o, l_)
        for i in range(T):
            assert got[i] <= _room([o[i]], [l_[i]])[0] * (1 + 1e-6) + 1e-12
        assert got.sum() <= 0.15 * l_.max() * (1 + 1e-6) + 1e-12
        perm = rng.permutation(T)
        assert np.allclose(_room(o[perm], l_[perm]), got[perm], rtol=1e-6, atol=1e-12)
        j = int(rng.integers(T)); l2 = l_.copy(); l2[j] = min(1.0, l2[j] * 1.5 + 0.01)
        assert _room(o, l2)[j] >= got[j] * (1 - 1e-6) - 1e-12


def test_the_models_room_follows_the_rule_on_a_stand():
    plant = {"hazel": (100, 6.0), "oak": (60, 20.0)}
    alone = _stand(["hazel", "oak"], plant, (("hazel", 0.11), ("oak", 0.002)), entry_room=0.15)
    with_birch = _stand(["hazel", "oak", "birch"], plant | {"birch": (40, 14.0)}, (("hazel", 0.11), ("oak", 0.002), ("birch", 0.38)), entry_room=0.15)
    assert with_birch["hazel"] <= alone["hazel"] * 1.0001, (alone, with_birch)
    big = _stand(["hazel", "oak"], plant, (("hazel", 0.11), ("oak", 0.002)), entry_room=1e6)  # a room never full: each kind its offer x light
    for k in alone:
        assert alone[k] <= big[k] * 1.0001, (k, alone, big)


@pytest.mark.parametrize("kind, settings, count, diameter, height, expected", [
    # On less ground the same stems carry less pine leaf under equation 4
    # and more under equation 6. Oak stays constant.
    ("pine", dict(leaf_stem="forrester2017_stand"), 10, 20., 15., [2, 1]),
    ("pine", dict(leaf_stem="forrester2017_density"), 30, 20., 15., [1, 2]),
    # In sparse and dense patches respectively, pine has more and less
    # leaf than oak under dynamic foliage. Static foliage gives less in both.
    ("pine", dict(canopy="forclim2009"), 16, 20., 15., [2, 1]),
    # Half as many hazels as oaks. Each stool has about four times the
    # leaf of an oak by crown, but the same by stem at these diameters.
    ("hazel", {}, 5, 5., 6., [1, 1]),
    ("hazel", dict(leaf_crown=(("hazel", 16.6),)), 5, 5., 6., [2, 2]),
])
def test_merge_ranks_pairs_by_patch_leaf(kind, settings, count, diameter, height, expected):
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround

    model = runner("individuals", SyntheticGround.sites([{}], patches=1),
                   lib=load("british15").subset([kind, "oak"]),
                   patch_m2=None, slots=4, cohort_sizes=2, **({"canopy": "forclim1994"} | settings)).model
    # Equal diameter gaps leave the pair with less leaf first to merge.
    area = jnp.array([10000., 100.])
    tx = jnp.array([[0, 0, 1, 1]] * 2)
    n = jnp.array([[count, count, 10., 10.]] * 2)
    d = diameter + jnp.array([0., 1., 0., 1.])
    h = jnp.full_like(n, height)
    state = dict(n=n, h=h, tx=tx, slow=jnp.zeros_like(n), frac=area / model.cell_area,
                 d0=d - rates.dbh(h, model.params0["h_max"][tx]))
    merged = model._merge(state, model.params0, jnp.ones_like(area))
    np.testing.assert_array_equal((merged["n"][:, :2] > 0).sum(-1), expected)
    np.testing.assert_array_equal((merged["n"] > 0).sum(-1), 3)
    np.testing.assert_array_equal(merged["n"].sum(-1), n.sum(-1))
    # Trunk area is proportional to squared diameter. Keep it for each kind.
    merged_h, merged_n, pe, _ = model._elements(merged, model.params0)
    after = merged_n * rates.stem_dbh(merged_h, pe) ** 2
    np.testing.assert_allclose(after.reshape(2, 2, 2).sum(-1), (n * d**2).reshape(2, 2, 2).sum(-1), rtol=1e-6)
