import jax.numpy as jnp
import numpy as np
import pytest

from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.taxa.library import load

SITES = [{"t_mean": 9.0, "precip": 900.0}]


class _Water:
    def __init__(self, g, depth):
        self.g, self.depth = g, depth

    def __getattr__(self, k):
        return getattr(self.g, k)

    def forcing(self, years):
        f = self.g.forcing(years)
        sf = np.asarray(f["site_fraction"])
        return f | {"water_depth": np.full(sf.shape + (12,), self.depth)}


def test_limits_follow_the_waterlogging_scale():
    lim = np.asarray(rates.wet_limit_sat(jnp.asarray([0.0, 0.25, 0.5, 0.75, 1.0])))
    np.testing.assert_allclose(lim, [3.0, 10.5, 30.0, 183.0, 365.0], rtol=1e-6)


def test_dry_ground_is_the_old_rule():
    g = _Water(SyntheticGround.sites(SITES, patches=2), 5.0)
    a = runner("bins", g, seed_rain=1.0).run(range(15), seed=1)[1]
    b = runner("bins", g, seed_rain=1.0, wet_rule="limits").run(range(15), seed=1)[1]
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-12)


@pytest.mark.parametrize("lib,taxon,enters", [("british15", "beech", False), ("riparian", "white_willow", True)])
def test_a_high_water_table_bars_intolerant_seedlings(lib, taxon, enters):
    from weald.taxa.library import load
    g = _Water(SyntheticGround.sites(SITES, patches=2), 0.1)
    raw = runner("bins", g, lib=load(lib).subset([taxon]), seed_rain=1.0, wet_rule="limits").run(range(15), seed=1)[1]
    assert (np.asarray(raw)[..., 0].sum() > 0) == enters


def test_full_hazard_when_drowned_all_season_for_any_taxon():
    p = {"wl_tol": jnp.asarray([0.0, 0.725]), "flood_lim": jnp.asarray([3.5, 180.0])}  # beech-like, alder-like
    wd = jnp.zeros((1, 12))
    over, beyond = rates.wet_stress(wd, jnp.zeros(1), 0.3, p, "season")
    np.testing.assert_allclose(np.asarray(beyond), 1.0)
    _, b2 = rates.wet_stress(wd, jnp.zeros(1), 0.3, p, "double")
    assert float(b2[0, 1]) < 0.5  # alder cannot reach twice its limit within one season


def test_months_ramp_spares_grown_alder_and_still_bars_its_seedlings():
    p = {"wl_tol": jnp.asarray([0.0, 0.725, 0.85]), "flood_lim": jnp.asarray([3.5, 180.0, 190.0])}  # beech-, alder-, willow-like
    wd = jnp.zeros((1, 12))
    over, beyond = rates.wet_stress(wd, jnp.zeros(1), 0.3, p, "months", "score_or_flood")
    over, beyond = np.asarray(over)[0], np.asarray(beyond)[0]
    assert over[1] > 1 and beyond[1] < 0.05  # alder cannot sprout on ground wet all season, but grown alder hardly dies
    assert over[2] <= 1 and beyond[2] == 0.0
    assert beyond[0] > 0.9
    _, flooded = rates.wet_stress(wd, jnp.full(1, 365.0), 0.3, p, "months", "score_or_flood")
    assert float(flooded[0, 1]) == 1.0  # a year under standing water: alder at full hazard, as under beaver ponds


def test_the_slope_is_the_same_for_every_taxon():
    p = {"wl_tol": jnp.asarray([0.0, 0.5]), "flood_lim": jnp.asarray([3.5, 30.0])}
    _, b = rates.wet_stress(jnp.full((1, 12), 9.0), jnp.asarray([3.5 + 61.0]), 0.3, p, "months", "score")
    _, c = rates.wet_stress(jnp.full((1, 12), 9.0), jnp.asarray([30.0 + 61.0]), 0.3, p, "months", "score")
    assert float(b[0, 0]) == pytest.approx(float(c[0, 1]))


def test_old_rules_by_name():
    p = {"wl_tol": jnp.asarray([0.725]), "flood_lim": jnp.asarray([180.0])}
    wd = jnp.zeros((1, 12))
    o, b = rates.wet_stress(wd, jnp.zeros(1), 0.3, p, "season", "score")
    assert float(o[0, 0]) == pytest.approx(183.0 / float(rates.wet_limit_sat(jnp.asarray(0.725))))
    assert float(b[0, 0]) == 1.0


def test_alder_own_limit_spares_it_a_season_saturated_and_the_table_rules_the_rest():
    lib = load("british15")
    sat_lim = lib.optional(["sat_lim"])["sat_lim"]
    i = lib.names.index("alder")
    assert sat_lim[i] == 183 and np.isnan(np.delete(sat_lim, i)).all()
    p = {"wl_tol": jnp.asarray(lib.value("wl_tol")), "flood_lim": jnp.asarray(lib.value("flood_lim")), "sat_lim": jnp.asarray(sat_lim)}
    wd = jnp.zeros((1, 12))
    over, beyond = (np.asarray(x)[0] for x in rates.wet_stress(wd, jnp.zeros(1), 0.3, p, "months", "direct"))
    assert over[i] <= 1 and beyond[i] == 0.0  # seedlings settle and grown trees live
    o_score, b_score = (np.asarray(x)[0] for x in rates.wet_stress(wd, jnp.zeros(1), 0.3, p, "months", "score"))
    assert o_score[i] > 1
    np.testing.assert_array_equal(np.delete(over, i), np.delete(o_score, i))
    np.testing.assert_array_equal(np.delete(beyond, i), np.delete(b_score, i))
    _, flooded = rates.wet_stress(wd, jnp.full(1, 365.0), 0.3, p, "months", "direct")
    assert float(np.asarray(flooded)[0, i]) == 1.0  # standing water all year still kills


def test_graded_wet_slows_by_the_share_of_roots_under_water():
    p = {"wl_tol": jnp.asarray([0.0, 0.73]), "root_beta": jnp.asarray([0.966, 0.966])}
    f = lambda d, w=0.0: np.asarray(rates.wet_room(jnp.full((1, 12), d), p, w))[0]  # noqa: E731
    np.testing.assert_allclose(f(0.0), [0.0, 0.73])
    np.testing.assert_allclose(f(0.4), 1 - 0.966**40 * np.array([1.0, 0.27]))
    assert (f(9.0) > 0.999).all()
    assert (f(0.4, 0.25) < f(0.4)).all()  # winter water adds at its weight


def test_wet_outside_the_combine_rule_slows_growth_in_full():
    one = jnp.ones(2)
    drv = {"f_gdd": one, "f_drought": one, "f_wet": jnp.asarray([0.25, 1.0])}
    p = {"r": one, "h_max": jnp.full(2, 30.0), "lc": jnp.zeros(2)}
    _, inside = rates.optimum_times_reduction(jnp.full(2, 10.0), jnp.ones(2), drv, p, "square_root")
    _, outside = rates.optimum_times_reduction(jnp.full(2, 10.0), jnp.ones(2), drv, p, "square_root", wet="outside")
    np.testing.assert_allclose(outside / inside, [0.5, 1.0], rtol=1e-6)
