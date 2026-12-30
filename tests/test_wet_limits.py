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


def test_own_limits_spare_alder_a_season_saturated_and_the_table_rules_the_rest():
    lib = load("british15")
    o = lib.optional(["sat_lim", "sat_lim_repeated"])
    sat_lim = o["sat_lim"]
    i = lib.names.index("alder")
    own = o["sat_lim_repeated"] == 1  # one-season tests (Frye 1992) are lower bounds and leave the table in charge
    assert sat_lim[i] == 183 and own.sum() == 1 and (~np.isnan(sat_lim)).sum() > 1
    p = {"wl_tol": jnp.asarray(lib.value("wl_tol")), "flood_lim": jnp.asarray(lib.value("flood_lim")), "sat_lim": jnp.asarray(sat_lim),
         "sat_lim_repeated": jnp.asarray(o["sat_lim_repeated"])}
    wd = jnp.zeros((1, 12))
    over, beyond = (np.asarray(x)[0] for x in rates.wet_stress(wd, jnp.zeros(1), 0.3, p, "months", "direct"))
    assert over[i] <= 1 and beyond[i] == 0.0  # seedlings settle and grown trees live
    o_score, b_score = (np.asarray(x)[0] for x in rates.wet_stress(wd, jnp.zeros(1), 0.3, p, "months", "score"))
    assert o_score[i] > 1
    np.testing.assert_array_equal(over[~own], o_score[~own])
    np.testing.assert_array_equal(beyond[~own], b_score[~own])
    o_any, _ = (np.asarray(x)[0] for x in rates.wet_stress(wd, jnp.zeros(1), 0.3, p, "months", "direct_any"))
    anyown = ~np.isnan(sat_lim)
    assert (o_any[anyown] <= o_score[anyown] + 1e-12).all() and (o_any[anyown] != o_score[anyown]).sum() > 1  # the old rule, by name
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
def test_sourced_growth_slows_with_saturated_days_and_leaves_the_rest_to_the_table():
    lib = load("british15")
    o = lib.optional(["sat_lim", "sat_growth"])
    p = {k: jnp.asarray(v) for k, v in o.items()}
    names = lib.names
    dry, half, wet = (jnp.full((1, 12), d) for d in (9.0, 9.0, 0.0))
    half = half.at[..., 3:5].set(0.0)  # April and May saturated: 61 days
    g = {k: np.asarray(rates.wet_growth(w, 0.3, p))[0] for k, w in (("dry", dry), ("half", half), ("wet", wet))}
    i = {n: names.index(n) for n in ("rowan", "lime", "oak", "alder", "beech")}
    assert g["dry"][i["lime"]] == 1.0 and np.isnan(g["dry"][i["beech"]])
    assert g["wet"][i["rowan"]] == 0.0 and g["wet"][i["lime"]] == pytest.approx(0.71) and g["wet"][i["oak"]] == 1.0
    assert g["half"][i["lime"]] == pytest.approx(1 - 0.29 * 61 / 120)
    assert g["wet"][i["alder"]] == pytest.approx(0.65)


@pytest.mark.parametrize("rule", ["limits", "graded"])
def test_depth_stand_in_follows_the_forcing(rule, capsys):
    g = SyntheticGround.sites(SITES, patches=2)
    r = runner("bins", g, wet_rule=rule, water="tracked")
    r.forcing(range(1))
    assert "water_depth=99m" in r.settings_line() == r.settings
    assert r.settings in capsys.readouterr().err
    r.ground = _Water(g, 0.1)
    assert np.allclose(r.forcing(range(1, 2))["water_depth"], 0.1)
    assert "water_depth=99m" not in r.settings


def test_flood_floor_moves_entry_and_hazard_only_for_short_limits():
    p = {"wl_tol": jnp.zeros(2), "flood_lim": jnp.array([3.5, 37.5])}
    fd = jnp.array([12., 20., 21., 38.])
    wd = jnp.ones((4, 12))
    over, beyond = rates.wet_stress(wd, fd, 0.3, p, "months", "score_or_flood", 20.)
    np.testing.assert_array_equal(over <= 1, [[True, True], [True, True], [False, True], [False, False]])
    np.testing.assert_allclose(beyond * rates.WET_RAMP_DAYS, [[0, 0], [0, 0], [1, 0], [18, 0.5]])
    # One saturated month still exceeds the short limit by 27 days.
    _, wet = rates.wet_stress(wd.at[:, 4].set(0.), fd, 0.3, p, "months", "score_or_flood", 20.)
    np.testing.assert_allclose(wet[:, 0] * rates.WET_RAMP_DAYS, 27.)


@pytest.mark.parametrize("floor, rule", [(-1, "limits"), (366, "limits"), (20, "graded")])
def test_invalid_flood_floor(floor, rule):
    with pytest.raises(ValueError, match="flood_floor"):
        runner("bins", SyntheticGround.sites(SITES), wet_rule=rule, flood_floor=floor)


def test_flood_floor_needs_flood_days():
    r = runner("bins", SyntheticGround.sites(SITES), flood_floor=20.)
    with pytest.raises(ValueError, match="flood_days"):
        r.model._need({})


@pytest.mark.parametrize("ramp", ["season", "months", "double"])
def test_flood_entry_uses_standing_water_trial_only_for_entry(ramp):
    lib = load("british15+riparian")
    p = runner("bins", SyntheticGround.sites(SITES), lib=lib, flood_entry=True).params
    days = jnp.array([120., 121., 120.])
    wd = jnp.full((3, 12), 1.).at[2].set(0.)
    args = (wd, days, 0.3, p, ramp, "direct")
    old, hazard = rates.wet_stress(*args)
    new, trial_hazard = rates.wet_stress(*args, flood_entry=True)
    trial = [lib.names.index(k) for k in ("oak", "elm", "ash", "lime", "birch", "rowan")]
    assert np.sum(np.asarray(old)[0, trial] <= 1) == 1
    assert np.all(np.asarray(new)[0, trial] <= 1)
    assert np.all(np.asarray(new)[1, trial] > 1)
    assert new[2, lib.names.index("lime")] > 1
    other = np.isnan(p["flood_entry_min"])
    np.testing.assert_array_equal(new[:, other], old[:, other])
    np.testing.assert_array_equal(trial_hazard, hazard)


def test_flood_entry_requires_active_gate_and_flood_days():
    g = SyntheticGround.sites(SITES)
    for opts in ({"wet_rule": "weald"}, {"wet_seedlings": False}):
        with pytest.raises(ValueError, match="flood_entry"):
            runner("bins", g, flood_entry=True, **opts)
    r = runner("bins", g, flood_entry=True)
    f = g.forcing(range(1))
    f.pop("flood_days", None)
    with pytest.raises(ValueError, match="flood_days"):
        r.model._need(f)


@pytest.mark.parametrize("ramp", ["season", "months", "double"])
def test_trial_entry_separates_saturation_from_adult_deaths(ramp):
    lib = load("british15+riparian")
    p = runner("bins", SyntheticGround.sites(SITES), lib=lib, wet_days="trial_entry").params
    a = rates.WET_SEASON[0]
    wd = jnp.ones((3, 12)).at[:, a:a+3].set(0.).at[2, a+3].set(0.)
    args = wd, jnp.array([98., 121., 98.]), 0.3, p, ramp
    old, adult = rates.wet_stress(*args, "direct", flood_entry=True)
    new, unchanged = rates.wet_stress(*args, "trial_entry", flood_entry=True)
    oak = lib.names.index("oak")
    assert old[0, oak] > 1
    np.testing.assert_array_equal(new[:, oak] <= 1, [True, False, False])
    sat_only, _ = rates.wet_stress(*args, "trial_entry")
    assert sat_only[0, oak] > 1
    other = np.isnan(p["flood_entry_min"])
    np.testing.assert_array_equal(new[:, other], old[:, other])
    np.testing.assert_array_equal(unchanged, adult)


def test_trial_entry_needs_saturation_gate_and_depth():
    g = SyntheticGround.sites(SITES)
    for opts in ({"wet_rule": "weald"}, {"wet_seedlings": False}, {"wet_slope": "hard"}):
        with pytest.raises(ValueError, match="trial_entry"):
            runner("bins", g, wet_days="trial_entry", **opts)
    with pytest.raises(ValueError, match="water_depth"):
        runner("bins", g, wet_days="trial_entry").model._need({})


def test_bank_grid_matches_direct_any_entry_with_different_adult_hazards():
    lib = load("british15+riparian")
    p = runner("bins", SyntheticGround.sites(SITES), lib=lib).params
    a, b = rates.WET_SEASON
    wd = jnp.ones((7, 1, 12)).at[:, 0, a:b].set(jnp.arange(b-a) >= jnp.arange(7)[:, None])
    for flood in (False, True):
        args = wd, jnp.arange(366), 0.3, p, "months"
        over, hazard = rates.wet_stress(*args, days="trial_entry", flood_entry=flood)
        both, relaxed = rates.wet_stress(*args, days="direct_any", flood_entry=flood)
        np.testing.assert_array_equal(over <= 1, both <= 1)
        assert hazard[1, 98, lib.names.index("oak")] > relaxed[1, 98, lib.names.index("oak")]


def test_flood_square_changes_only_adult_flood_fraction():
    lib = load("british15+riparian")
    p = runner("bins", SyntheticGround.sites(SITES), lib=lib, wet_ramp="flood_square").params
    oak = lib.names.index("oak")
    fd = p["flood_lim"][oak] + jnp.array([-0.1, 0., 0.5, 1., 1.1]) * rates.WET_RAMP_DAYS
    wd = jnp.ones((5, 12))
    old, linear = rates.wet_stress(wd, fd, 0.3, p, "months", "direct")
    new, curved = rates.wet_stress(wd, fd, 0.3, p, "flood_square", "direct")
    np.testing.assert_array_equal(old, new)
    np.testing.assert_allclose(curved, linear**2, atol=1e-7)
    np.testing.assert_allclose(curved[:, oak], [0, 0, 0.25, 1, 1])
    _, sat = rates.wet_stress(0 * wd, 0 * fd, 0.3, p, "months", "direct")
    _, mixed = rates.wet_stress(0 * wd, fd, 0.3, p, "flood_square", "direct")
    np.testing.assert_allclose(mixed, jnp.maximum(sat, curved))


def test_wet_options_fail_closed():
    g = SyntheticGround.sites(SITES)
    for key in ("wet_days", "wet_ramp", "flood_limits"):
        with pytest.raises(ValueError, match=key):
            runner("bins", g, **{key: "typo"})
    for opts in ({"wet_rule": "weald"}, {"wet_adults": False}):
        with pytest.raises(ValueError, match="flood_square"):
            runner("bins", g, wet_ramp="flood_square", **opts)
    with pytest.raises(ValueError, match="flood_days"):
        runner("bins", g, wet_ramp="flood_square").model._need({})
    with pytest.raises(ValueError, match="flood_limits"):
        runner("bins", g, wet_rule="weald", flood_limits="fnr_checked")
    with pytest.raises(ValueError, match="flood_days"):
        runner("bins", g, flood_limits="fnr_checked").model._need({})
    p = runner("bins", g).params
    wd, fd = jnp.ones((1, 12)), jnp.zeros(1)
    with pytest.raises(ValueError, match="wet_ramp"):
        rates.wet_stress(wd, fd, 0.3, p, ramp="typo")
    with pytest.raises(ValueError, match="wet_days"):
        rates.wet_stress(wd, fd, 0.3, p, days="typo")


def test_flood_limits_fnr_checked_replaces_misassigned_elm_and_fnr_classes():
    lib = load("british15+riparian+british_more")
    g = SyntheticGround.sites(SITES)
    base = runner("bins", g, lib=lib).params
    checked = runner("bins", g, lib=lib, flood_limits="fnr_checked").params
    for taxon, expected in rates.FLOOD_LIM_FNR_CHECKED.items():
        i = lib.names.index(taxon)
        assert float(checked["flood_lim"][i]) == pytest.approx(expected)
    unchanged = np.array([i for i, n in enumerate(lib.names) if n not in rates.FLOOD_LIM_FNR_CHECKED])
    np.testing.assert_array_equal(np.asarray(checked["flood_lim"])[unchanged], np.asarray(base["flood_lim"])[unchanged])
    # Elm drops from 120 to 11.0 d (barred at 40 d); birch rises from 23 to 30.5 d (admitted at 25 d).
    wd = jnp.full((2, 12), 5.0)
    fd = jnp.array([25.0, 40.0])
    over_old, _ = rates.wet_stress(wd, fd, 0.3, base, "months", "direct")
    over_new, _ = rates.wet_stress(wd, fd, 0.3, checked, "months", "direct")
    elm, birch = lib.names.index("elm"), lib.names.index("birch")
    assert float(over_old[1, elm]) <= 1.0 and float(over_new[1, elm]) > 1.0
    assert float(over_old[0, birch]) > 1.0 and float(over_new[0, birch]) <= 1.0
    assert float(rates.wet_limit_sat(jnp.asarray(lib.taxa["elm"]["wl_tol"]["value"]))) == pytest.approx(11.0, abs=0.05)


def test_score_or_flood_uses_selected_elm_limit_even_without_flooding():
    lib = load("british15")
    elm = lib.names.index("elm")
    g = SyntheticGround.sites(SITES)
    wd = jnp.full((1, 12), 5.0).at[:, 4].set(0.0)
    for days in ("direct", "score_or_flood"):
        for limits in ("library", "fnr_checked"):
            p = runner("bins", g, lib=lib, wet_days=days, flood_limits=limits).params
            over, hazard = rates.wet_stress(wd, jnp.zeros(1), 0.3, p, "months", days)
            admitted = days == "score_or_flood" and limits == "library"
            assert (float(over[0, elm]) <= 1.0) == admitted
            assert (float(hazard[0, elm]) == 0.0) == admitted


def test_oak_flood_band_preserves_saturation_other_kinds_and_adult_hazard():
    lib = load("british15+riparian")
    g = SyntheticGround.sites(SITES)
    oak = lib.names.index("oak")
    fd = jnp.array([90., 97., 98., 120., 150., 181., 98.])
    wd = jnp.ones((len(fd), 12)).at[-1].set(0.)
    gates, hazards = [], []
    for band in (False, True):
        r = runner("bins", g, lib=lib, oak_flood_band=band)
        gate, hazard = r.model._wet_gate(wd, fd, r.params, jnp.float32)
        gates.append(gate)
        hazards.append(hazard)
    np.testing.assert_array_equal(*hazards)
    np.testing.assert_array_equal(*(np.delete(x, oak, axis=1) for x in gates))
    np.testing.assert_array_equal(gates[0][:, oak], [1, 1, 0, 0, 0, 0, 0])
    np.testing.assert_allclose(gates[1][:, oak], [1, 53/60, 52/60, .5, 0, 0, 0])
    with pytest.raises(ValueError, match="flood_days"):
        r.model._need({})
    for opts in ({"wet_rule": "graded"}, {"wet_seedlings": False}, {"flood_entry": True}, {"flood_floor": 20}):
        with pytest.raises(ValueError, match="oak_flood_band"):
            runner("bins", g, lib=lib, oak_flood_band=True, **opts)


@pytest.mark.parametrize("share", [0., .5, 1.])
def test_birch_flood_entry_pools_after_testing_each_species(share):
    lib = load("british15+riparian")
    g = SyntheticGround.sites(SITES)
    birch = lib.names.index("birch")
    fd = jnp.array([23.5, 24., 30.5, 31., 37.5, 38., 31.])
    wd = jnp.ones((len(fd), 12)).at[-1].set(0.)
    gates, hazards = [], []
    for mix in (None, share):
        r = runner("bins", g, lib=lib, flood_limits="fnr_checked", flood_downy_share=mix)
        gate, hazard = r.model._wet_gate(wd, fd, r.params, jnp.float32)
        gates.append(gate)
        hazards.append(hazard)
    np.testing.assert_array_equal(*hazards)
    np.testing.assert_array_equal(*(np.delete(x, birch, axis=1) for x in gates))
    np.testing.assert_array_equal(gates[0][:, birch], [1, 1, 1, 0, 0, 0, 0])
    np.testing.assert_array_equal(gates[1][:, birch], [1, share, share, share, share, 0, 0])
    with pytest.raises(ValueError, match="flood_days"):
        r.model._need({})


def test_birch_flood_entry_refuses_conflicting_settings():
    g = SyntheticGround.sites(SITES)
    for opts in ({"flood_limits": "library"}, {"wet_seedlings": False}, {"flood_entry": True},
                 {"flood_floor": 20}, {"flood_downy_share": -0.1}, {"flood_downy_share": 1.1}):
        with pytest.raises(ValueError, match="flood_downy_share"):
            runner("bins", g, **({"flood_limits": "fnr_checked", "flood_downy_share": 0.5} | opts))


def test_goat_willow_score_changes_entry_and_adult_harm_for_caprea_only():
    lib = load("british15+riparian")
    g = SyntheticGround.sites(SITES)
    base = runner("bins", g, lib=lib, flood_limits="fnr_checked").params
    r = runner("bins", g, lib=lib, flood_limits="fnr_willow")
    i = lib.names.index("willow")
    expected = np.array(base["flood_lim"])
    assert expected[i] == 37
    expected[i] = 10.5 * (30 / 10.5) ** 0.84  # score 1 + 4 * 0.46 lies between 2 and 3
    np.testing.assert_allclose(r.params["flood_lim"], expected, rtol=1e-6)
    wd = jnp.full((3, 12), 0.5)
    fd = jnp.array([25., 26., 37.])
    gate, harm = r.model._wet_gate(wd, fd, r.params, jnp.float32)
    np.testing.assert_array_equal(gate[:, i], [1, 0, 0])
    np.testing.assert_allclose(harm[:, i], np.maximum(0, fd - expected[i]) / rates.WET_RAMP_DAYS, atol=1e-7)
    with pytest.raises(ValueError, match="flood_days"):
        r.model._need({})
    with pytest.raises(ValueError, match="goat willow"):
        runner("bins", g, lib=lib.subset(["white_willow"]), flood_limits="fnr_willow")


def test_direct_or_flood_preserves_alder_peat_and_raises_riparian_saturation():
    lib = load("british15+riparian")
    g = SyntheticGround.sites(SITES)
    p = runner("bins", g, lib=lib, flood_limits="fnr_checked", wet_days="direct_or_flood").params
    a, b = rates.WET_SEASON
    wd = jnp.full((4, 12), 5.0)
    wd = wd.at[0, a:b].set(0.0)         # 6 months = 183 d (permanently saturated carr/peat)
    wd = wd.at[1, a : a + 1].set(0.0)   # 1 month = 30.5 d
    wd = wd.at[2, a : a + 3].set(0.0)   # 3 months = 91.5 d
    fd = jnp.zeros(4)
    o_dof, b_dof = rates.wet_stress(wd, fd, 0.3, p, "months", "direct_or_flood")
    o_sof, b_sof = rates.wet_stress(wd, fd, 0.3, p, "months", "score_or_flood")
    o_dir, b_dir = rates.wet_stress(wd, fd, 0.3, p, "months", "direct")
    idx = {n: lib.names.index(n) for n in ("alder", "white_willow", "oak", "ash", "birch", "aspen", "elm", "beech")}
    # 6 saturated months: score_or_flood falsely bars alder (183 > 180), direct_or_flood keeps sat_lim_repeated (183).
    assert float(o_sof[0, idx["alder"]]) > 1.0 and float(b_sof[0, idx["alder"]]) > 0.0
    assert float(o_dof[0, idx["alder"]]) <= 1.0 and float(b_dof[0, idx["alder"]]) == 0.0
    np.testing.assert_allclose(np.asarray(o_dof[0, idx["alder"]]), np.asarray(o_dir[0, idx["alder"]]))
    assert float(o_dof[0, idx["white_willow"]]) <= 1.0 and float(b_dof[0, idx["white_willow"]]) == 0.0
    # 1 saturated month: direct bars oak/ash/birch/aspen; direct_or_flood admits them while still barring elm & beech.
    for k in ("oak", "ash", "birch", "aspen"):
        assert float(o_dir[1, idx[k]]) > 1.0
        assert float(o_dof[1, idx[k]]) <= 1.0 and float(b_dof[1, idx[k]]) == 0.0
    for k in ("elm", "beech"):
        assert float(o_dof[1, idx[k]]) > 1.0 and float(b_dof[1, idx[k]]) > 0.0
    # 3 saturated months: oak stays admitted (91.5 <= 97), ash is barred (91.5 > 37.5).
    assert float(o_dof[2, idx["oak"]]) <= 1.0 and float(b_dof[2, idx["oak"]]) == 0.0
    assert float(o_dof[2, idx["ash"]]) > 1.0 and float(b_dof[2, idx["ash"]]) > 0.0
    # Guards: wet_rule limits and water_depth required.
    with pytest.raises(ValueError, match="direct_or_flood"):
        runner("bins", g, wet_rule="weald", wet_days="direct_or_flood")
    with pytest.raises(ValueError, match="water_depth"):
        runner("bins", g, wet_days="direct_or_flood").model._need({})


class _FloodSeries:
    def __init__(self, g, days, depth=5.0):
        self.g, self.days, self.depth = g, np.asarray(days, float), depth

    def __getattr__(self, k):
        return getattr(self.g, k)

    def forcing(self, years):
        f = self.g.forcing(years)
        sf = np.asarray(f["site_fraction"])
        d = self.days[np.asarray(list(years), int)]
        fd = np.broadcast_to(d.reshape((-1,) + (1,) * (sf.ndim - 1)), sf.shape)
        return f | {"flood_days": fd, "water_depth": np.full(sf.shape + (12,), self.depth)}


@pytest.mark.parametrize("rep", ["bins", "individuals"])
def test_wet_years_delays_adult_deaths_resets_on_dry_year_and_keeps_entry_gate(rep):
    from weald.core.model import RAW
    lib = load("british15").subset(["oak", "beech", "alder"])
    base_g = SyntheticGround.sites(SITES, patches=10)
    # Alternating [120, 120, 0, 120, 120] never hits 3 consecutive years; [120, 120, 120, 120, 120] hits at year index 2.
    seq_alt = [120.0, 120.0, 0.0, 120.0, 120.0]
    seq_run = [120.0, 120.0, 120.0, 120.0, 120.0]
    r_alt = runner(rep, _FloodSeries(base_g, seq_alt), lib=lib, wet_years=3, seed_rain=1.0, number="mean" if rep == "bins" else "whole")
    r_run = runner(rep, _FloodSeries(base_g, seq_run), lib=lib, wet_years=3, seed_rain=1.0, number="mean" if rep == "bins" else "whole")
    # Plant grown stems (15 m) so adults exist from year 0.
    st0 = r_run.init_state()
    for name in lib.names:
        st0, _ = r_run.plant(st0, name, 40.0, height=15.0, seed=1, year=0)
    st_alt, raw_alt, _ = r_alt.run(range(5), seed=1, state=st0)
    st_run, raw_run, _ = r_run.run(range(5), seed=1, state=st0)
    flood_i, rec_i = RAW.index("flood"), RAW.index("recruits")
    dead_alt = np.asarray(raw_alt)[..., flood_i]
    dead_run = np.asarray(raw_run)[..., flood_i]
    rec_run = np.asarray(raw_run)[..., rec_i]
    # Alternating sequence never reaches 3 consecutive wet years -> zero adult flood deaths for all taxa.
    assert float(dead_alt.sum()) == 0.0
    active = np.asarray(st_alt["frac"]) > 0
    assert np.all(np.asarray(st_alt["wet_streak"])[active][..., [0, 1]] == 2)
    assert np.all(np.asarray(st_alt["wet_streak"])[~active] == 0)
    assert np.all(np.asarray(st_alt["wet_streak"])[..., 2] == 0)  # alder never exceeds 180 d
    # Continuous 120 d: years 0 and 1 have 0 flood deaths for oak & beech; years 2..4 have > 0 flood deaths!
    assert float(dead_run[:2].sum()) == 0.0
    assert float(dead_run[2:, ..., 0].sum()) > 0.0 and float(dead_run[2:, ..., 1].sum()) > 0.0
    assert float(dead_run[..., 2].sum()) == 0.0  # alder stays below 180 d
    # Entry gate still bars oak (97 d) and beech (5 d) from year 0 despite wet_years=3, while admitting alder on bare ground.
    _, raw_bare, _ = r_run.run(range(5), seed=1)
    rec_bare = np.asarray(raw_bare)[..., rec_i]
    assert float(rec_bare[..., 0].sum()) == 0.0 and float(rec_bare[..., 1].sum()) == 0.0
    assert float(rec_bare[..., 2].sum()) > 0.0
    # Save/resume invariance mid-streak (2 years then 3 years == 5 years).
    st_mid, raw_a, _ = r_run.run(range(2), seed=1, state=st0)
    st_end, raw_b, _ = r_run.run(range(2, 5), seed=1, state=st_mid)
    np.testing.assert_allclose(np.concatenate([np.asarray(raw_a), np.asarray(raw_b)], 0), np.asarray(raw_run), rtol=1e-12)
    np.testing.assert_array_equal(np.asarray(st_end["wet_streak"]), np.asarray(st_run["wet_streak"]))


def test_wet_years_compact_matches_dense_and_fails_closed():
    lib = load("british15").subset(["oak", "alder"])
    base_g = SyntheticGround.sites(SITES, patches=10)
    g = _FloodSeries(base_g, [120.0, 120.0, 120.0, 0.0, 120.0])
    r_dense = runner("bins", g, lib=lib, wet_years=2, compact=False, number="whole", seed_rain=1.0)
    r_comp = runner("bins", g, lib=lib, wet_years=2, compact=True, number="whole", seed_rain=1.0)
    st0 = r_dense.init_state()
    st0, _ = r_dense.plant(st0, "oak", 300.0, height=15.0, seed=1, year=0)
    s1, o1, _ = r_dense.run(range(5), seed=1, state=st0)
    s2, o2, _ = r_comp.run(range(5), seed=1, state=st0)
    np.testing.assert_allclose(np.asarray(o1), np.asarray(o2), rtol=1e-12)
    np.testing.assert_array_equal(np.asarray(s1["wet_streak"]), np.asarray(s2["wet_streak"]))
    # Fail-closed checks.
    for bad in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="wet_years"):
            runner("bins", base_g, wet_years=bad)
    for opts in ({"wet_rule": "graded"}, {"wet_adults": False}, {"wet_slope": "hard"}):
        with pytest.raises(ValueError, match="wet_years"):
            runner("bins", base_g, wet_years=2, **opts)
    with pytest.raises(ValueError, match="wet_years.*flood_stress"):
        runner("bins", base_g, wet_years=3, mortality=("background_max_age",))
    with pytest.raises(ValueError, match="wet_years"):
        runner("bins", base_g, wet_years=2).model._need({})
    # State grown with wet_years=1 lacks wet_streak -> refuse loudly.
    st_plain = runner("bins", base_g, lib=lib).init_state()
    with pytest.raises(ValueError, match="wet_streak"):
        r_dense.run(range(1), seed=1, state=st_plain)


@pytest.mark.parametrize("rep", ["bins", "individuals"])
def test_seedling_flood_kills_submerged_seedling_bank_and_respects_rules(rep):
    from weald.core.model import RAW
    lib = load("british15").subset(["beech", "oak", "alder"])
    base_g = SyntheticGround.sites(SITES, patches=10)
    # Year 0 dry (all enter sdl), years 1..14 flooded at 150 d and 0 m water_depth (alder 180/183 d safe; beech 5 d and oak 97 d exceeded).
    seq = [0.0] + [150.0] * 14
    class _DryThenWet(_FloodSeries):
        def forcing(self, years):
            f = super().forcing(years)
            ys = np.asarray(list(years), int)
            wd = np.where(ys == 0, 99.0, 0.0).reshape((-1,) + (1,) * (f["water_depth"].ndim - 1))
            return f | {"water_depth": np.broadcast_to(wd, f["water_depth"].shape).copy()}
    g = _DryThenWet(base_g, seq)
    common = dict(lib=lib, seed_rain=50.0, seedling_stage=True, seedling_end="lowland",
                  establishment="counted_young", entry_cap="none", young_end="low", count_once=True,
                  disturbance="none", number="mean" if rep == "bins" else "whole")
    if rep == "individuals":
        common |= {"patch_m2": 900.0, "slots": 1536}
    r_none = runner(rep, g, seedling_flood="none", **common)
    r_haz = runner(rep, g, seedling_flood="hazard", **common)
    r_gate = runner(rep, g, seedling_flood="gate", **common)
    st_n, raw_n, _ = r_none.run(range(15), seed=1)
    st_h, raw_h, _ = r_haz.run(range(15), seed=1)
    st_g, raw_g, _ = r_gate.run(range(15), seed=1)
    rec_i = RAW.index("recruits")
    rec_n = np.asarray(raw_n)[..., rec_i].sum(axis=(0, 1, 2, 3))
    rec_h = np.asarray(raw_h)[..., rec_i].sum(axis=(0, 1, 2, 3))
    rec_g = np.asarray(raw_g)[..., rec_i].sum(axis=(0, 1, 2, 3))
    # Default "none" lets beech and oak emerge through 14 straight flooded years!
    assert rec_n[0] > 0.0 and rec_n[1] > 0.0 and rec_n[2] > 0.0
    # "gate" wipes beech and oak in year 1 (zero recruitment!) while alder stays intact.
    assert rec_g[0] == 0.0 and rec_g[1] == 0.0
    assert float(np.asarray(st_g["sdl"])[..., [0, 1], :].sum()) == 0.0
    assert rec_g[2] > 0.0
    # "hazard" sharply cuts beech recruitment relative to "none" while alder (within limits) matches.
    assert rec_h[0] < 0.35 * rec_n[0]
    assert rec_h[2] > 0.0
    # Exact analytical year-1 check for "hazard" (even with wet_years=3 delaying adult deaths!):
    r_haz_wy3 = runner(rep, g, seedling_flood="hazard", wet_years=3, **common)
    s0_n, _, _ = r_none.run(range(2), seed=1)
    s0_h, _, _ = r_haz.run(range(2), seed=1)
    s0_wy, _, _ = r_haz_wy3.run(range(2), seed=1)
    sdl_n = np.asarray(s0_n["sdl"]).sum(axis=-1)
    sdl_h = np.asarray(s0_h["sdl"]).sum(axis=-1)
    sdl_wy = np.asarray(s0_wy["sdl"]).sum(axis=-1)
    # In year 1 (150 d, 6 sat months = 183 d): beyond for beech (sat_lim=3.15) = (183-3.15)/183, oak (sat_lim=5.75) = (183-5.75)/183, alder = 0.
    p = r_none.params
    _, beyond = rates.wet_stress(jnp.zeros((1, 12)), jnp.array([150.0]), r_none.cfg.wet_depth, p, r_none.cfg.wet_ramp, r_none.cfg.wet_days)
    expected_ratio = np.exp(-rates.WET_HAZARD * np.asarray(beyond[0]))
    active = np.asarray(s0_n["frac"]) > 0
    for j in range(3):
        ratio_h = sdl_h[active][..., j] / sdl_n[active][..., j]
        ratio_wy = sdl_wy[active][..., j] / sdl_n[active][..., j]
        np.testing.assert_allclose(ratio_h, expected_ratio[j], rtol=1e-5)
        np.testing.assert_allclose(ratio_wy, expected_ratio[j], rtol=1e-5)


def test_seedling_flood_gate_interactions_compact_resume_and_guards():
    lib = load("british15").subset(["beech", "oak", "alder"])
    base_g = SyntheticGround.sites(SITES, patches=10)
    # Drained: year 0 dry, year 1 at 120 flood days (oak midpoint of 90..150 under oak_flood_band; inside 120 d flood_entry).
    g = _FloodSeries(base_g, [0.0, 120.0, 120.0], depth=5.0)
    common = dict(lib=lib, seed_rain=50.0, seed_rain_years=1, seedling_stage=True, seedling_end="lowland",
                  establishment="counted_young", entry_cap="none", young_end="low", count_once=True,
                  disturbance="none", number="whole")
    # oak_flood_band at 120 d scales oak sdl by 0.5 while wiping beech (0) and sparing alder (1).
    s_none, _, _ = runner("bins", g, seedling_flood="none", oak_flood_band=True, **common).run(range(2), seed=1)
    s_band, _, _ = runner("bins", g, seedling_flood="gate", oak_flood_band=True, **common).run(range(2), seed=1)
    active = np.asarray(s_none["frac"]) > 0
    np.testing.assert_allclose(np.asarray(s_band["sdl"])[active][..., 0, :].sum(-1), 0.0)
    np.testing.assert_allclose(np.asarray(s_band["sdl"])[active][..., 1, :].sum(-1),
                               0.5 * np.asarray(s_none["sdl"])[active][..., 1, :].sum(-1), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(s_band["sdl"])[active][..., 2, :].sum(-1),
                               np.asarray(s_none["sdl"])[active][..., 2, :].sum(-1), rtol=1e-6)
    # flood_entry=True at 120 d spares oak (flood_entry_min=120) while wiping beech.
    s_fe, _, _ = runner("bins", g, seedling_flood="gate", flood_entry=True, **common).run(range(2), seed=1)
    np.testing.assert_allclose(np.asarray(s_fe["sdl"])[active][..., 0, :].sum(-1), 0.0)
    np.testing.assert_allclose(np.asarray(s_fe["sdl"])[active][..., 1, :].sum(-1),
                               np.asarray(s_none["sdl"])[active][..., 1, :].sum(-1), rtol=1e-6)
    # Compact matches dense & save/resume matches continuous for both hazard and gate.
    for mode in ("hazard", "gate"):
        r_d = runner("bins", g, seedling_flood=mode, compact=False, **common)
        r_c = runner("bins", g, seedling_flood=mode, compact=True, **common)
        sd, od, _ = r_d.run(range(3), seed=1)
        sc, oc, _ = r_c.run(range(3), seed=1)
        np.testing.assert_allclose(np.asarray(od), np.asarray(oc), rtol=1e-12)
        np.testing.assert_allclose(np.asarray(sd["sdl"]), np.asarray(sc["sdl"]), rtol=1e-12)
        sm, oa, _ = r_d.run(range(1), seed=1)
        se, ob, _ = r_d.run(range(1, 3), seed=1, state=sm)
        np.testing.assert_allclose(np.concatenate([np.asarray(oa), np.asarray(ob)], 0), np.asarray(od), rtol=1e-12)
        np.testing.assert_allclose(np.asarray(se["sdl"]), np.asarray(sd["sdl"]), rtol=1e-12)
    # Fail-closed guards.
    with pytest.raises(ValueError, match="seedling_flood"):
        runner("bins", base_g, seedling_stage=True, seedling_flood="bogus")
    with pytest.raises(ValueError, match="seedling_flood"):
        runner("bins", base_g, seedling_stage=False, seedling_flood="hazard")
    for opts in ({"wet_rule": "weald"}, {"wet_rule": "graded"}, {"wet_slope": "hard"}):
        with pytest.raises(ValueError, match="seedling_flood"):
            runner("bins", base_g, seedling_stage=True, seedling_flood="gate", **opts)
    with pytest.raises(ValueError, match="seedling_flood"):
        runner("bins", base_g, seedling_stage=True, seedling_flood="hazard", wet_adults=False)
    with pytest.raises(ValueError, match="seedling_flood"):
        runner("bins", base_g, seedling_stage=True, seedling_flood="hazard", mortality=("background_max_age",))
    with pytest.raises(ValueError, match="seedling_flood"):
        runner("bins", base_g, seedling_stage=True, seedling_flood="gate", wet_seedlings=False)
    with pytest.raises(ValueError, match="seedling_flood"):
        runner("bins", base_g, seedling_stage=True, seedling_flood="gate").model._need({})
