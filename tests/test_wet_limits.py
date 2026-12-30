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
