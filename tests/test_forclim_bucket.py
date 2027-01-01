"""Water accounting on synthetic soils, including buckets smaller than a month's draw."""

from pathlib import Path

import numpy as np
import pytest

from weald.ground.synthetic import monthly_tas
from weald.processes import water


@pytest.fixture
def dry_grid():
    depth = np.arange(1, 151) / 100
    rain = np.arange(100, 401, 10)[:, None, None, None]
    amplitude = np.arange(11)[:, None, None, None]
    tas = np.tile(monthly_tas(np.array(10.), amplitude), (2, 1))
    pr = np.broadcast_to(rain / 12, (rain.size, 1, 2, 12))
    ratio = water.forclim_bucket(pr, water.thornthwaite(tas, 52), tas, water.AWC_PER_M * depth)
    return depth, rain, ratio, pr, tas


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="#82: empty and refilling months can alternate")
def test_dry_soils_get_no_drier_with_depth(dry_grid):
    _, _, ratio, _, _ = dry_grid
    assert np.all(np.diff(ratio, axis=-1) >= -1e-14)


def test_stable_draw_removes_dry_reversals_and_preserves_deep_soils(dry_grid):
    depth, _, monthly, pr, tas = dry_grid
    ratio = water.forclim_bucket(pr, water.thornthwaite(tas, 52), tas, water.AWC_PER_M * depth, stabilize=True)
    assert np.all(np.diff(ratio, axis=-1) >= -1e-14)
    np.testing.assert_array_equal(ratio[..., depth >= .8], monthly[..., depth >= .8])


def test_dry_shallow_and_deep_soils(dry_grid):
    depth, rain, ratio, _, _ = dry_grid

    # Issue 82, at 7 C amplitude and 240 or 350 mm/year.
    dry = ratio[7, np.isin(rain.ravel(), [240, 350])]
    assert np.all(dry[:, depth == .1] < dry[:, depth == .8])
    # Before the fix, 0.8 m and 1.5 m already respected the water budget.
    np.testing.assert_allclose(dry[:, np.isin(depth, [.8, 1.5])], [[.24787995, .25028785], [.42206556, .42468140]])


@pytest.mark.parametrize("options", [{}, {"steps": 4}, {"steps": 12}, {"stabilize": True},
                                     {"steps": 4, "stabilize": True}, {"full_access": True}])
def test_wet_shallow_soils_can_use_this_months_rain(options):
    tas = np.tile(monthly_tas(np.array(10.), np.array(6.5)), (2, 1))
    pet = water.thornthwaite(tas, 52)
    rain = np.arange(1500, 2001, 100)[:, None, None, None]
    pr = np.broadcast_to(rain / 12, (rain.size, 1, 2, 12))
    assert np.all(tas >= water.T_RAIN)
    assert np.all(pr >= pet)
    capacity = water.AWC_PER_M * np.array([.1, .3, .5, .8])
    np.testing.assert_array_equal(water.forclim_bucket(pr, pet, tas, capacity, **options), 1.)


def test_rainless_year_can_only_spend_initial_store():
    tas = np.full((1, 12), 10.)
    pet = np.full_like(tas, 100.)
    capacity = np.array([1., 15., 60., 120.])
    ratio = water.forclim_bucket(0 * tas, pet, tas, capacity, years=1)
    np.testing.assert_allclose(ratio * pet.sum(), capacity, rtol=1e-15)


@pytest.mark.parametrize("options", [{}, {"stabilize": True}, {"full_access": True}])
def test_monthly_balance_including_overflow(options):
    capacity = np.r_[np.geomspace(1e-10, 1000., 101), water.TM_CW]
    w = capacity
    for inflow, demand in [(0., 150.), (20., 80.), (12., 5.), (200., 0.), (0., 80.)]:
        available = w + inflow
        w, e = water._forclim_step(w, capacity, available, demand, np, **options)
        assert np.all((0 <= w) & (w <= capacity))
        assert np.all((0 <= e) & (e <= demand))
        overflow = np.maximum(available - e - capacity, 0.)
        np.testing.assert_allclose(w + e + overflow, available, rtol=2 * np.finfo(float).eps)


@pytest.mark.parametrize("leaf", [False, True])
def test_ring_experiment_spends_only_available_water(monkeypatch, leaf):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.drought_line_sun import bucket_index

    # April to October are the only warm months, so both masks count the same demand.
    tas = np.zeros((1, 2, 12))
    tas[..., 3:10] = 10.
    pr = np.full_like(tas, 20.)
    pet = np.full_like(tas, 100.)
    for capacity in (15., 60., 120.):
        expected = water.forclim_bucket(pr, pet, tas, capacity)
        np.testing.assert_allclose(bucket_index(pr, pet, tas, capacity, leaf)[:, 1], expected)


def test_four_steps_scale_draw_and_use_current_rain():
    # One month of demand, starting full at 60 mm. Each quarter adds 7 mm
    # and draws half the opening store (120 / 4 / 60).
    tas = np.full((1, 12), 10.)
    pr = np.zeros_like(tas)
    pet = np.zeros_like(tas)
    pr[0, 0] = 40.
    pet[0, 0] = 132.
    ratio = water.forclim_bucket(pr, pet, tas, 60., years=1, steps=4)
    np.testing.assert_allclose(ratio * 120, 30 + 18.5 + 12.75 + 9.875)


@pytest.mark.parametrize("steps", [1, 4])
@pytest.mark.parametrize("mean", [5., 8., 10.])
def test_full_access_preserves_depth_order(mean, steps):
    tas = np.tile(monthly_tas(np.array(mean), np.arange(11)[:, None, None, None]), (2, 1))
    rain = np.arange(100, 401, 10)[:, None, None, None]
    pr = np.broadcast_to(rain / 12, (rain.size, 1, 2, 12))
    capacity = water.AWC_PER_M * np.arange(1, 151) / 100
    ratio = water.forclim_bucket(pr, water.thornthwaite(tas, 52), tas, capacity, steps=steps, full_access=True)
    assert np.all(np.diff(ratio, axis=-1) >= -1e-14)


def test_draw_options_in_four_steps():
    tas = np.full((1, 12), 10.)
    pr = np.zeros_like(tas)
    pet = np.zeros_like(tas)
    pr[0, 0], pet[0, 0] = 40., 212.  # 7 mm inflow and 50 mm demand per step
    args = pr, pet, tas, 15.
    # Stable draw leaves 7 * 15 / 30 mm. Full access empties the store.
    for options, remaining in [({"stabilize": True}, 3.5), ({"full_access": True}, 0.)]:
        ratio = water.forclim_bucket(*args, years=1, steps=4, **options)
        np.testing.assert_allclose(ratio * 200, 15 + 28 - remaining)
    with pytest.raises(ValueError, match="choose either"):
        water.forclim_bucket(*args, years=1, stabilize=True, full_access=True)


def test_draw_name_matches_flags_and_rejects_bad_combinations():
    tas = np.tile(monthly_tas(np.array(10.), np.array(6.5)), (2, 1))
    pr = np.full((2, 12), 600. / 12)
    pet = water.thornthwaite(tas, 52)
    kbs = water.AWC_PER_M * np.array([0.1, 0.3, 1.0])
    np.testing.assert_array_equal(water.forclim_bucket(pr, pet, tas, kbs, draw="forclim"),
                                  water.forclim_bucket(pr, pet, tas, kbs))
    np.testing.assert_array_equal(water.forclim_bucket(pr, pet, tas, kbs, draw="stabilize"),
                                  water.forclim_bucket(pr, pet, tas, kbs, stabilize=True))
    np.testing.assert_array_equal(water.forclim_bucket(pr, pet, tas, kbs, draw="full_access"),
                                  water.forclim_bucket(pr, pet, tas, kbs, full_access=True))
    with pytest.raises(ValueError, match="unknown draw rule"):
        water.forclim_bucket(pr, pet, tas, kbs, draw="nonsense")
    with pytest.raises(ValueError, match="not both"):
        water.forclim_bucket(pr, pet, tas, kbs, draw="stabilize", stabilize=True)


def test_forclim_draw_reaches_synthetic_ground_and_model_tracked():
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround

    sites = [{"t_mean": 10.0, "precip": 850.0, "soil_depth": 0.1},
             {"t_mean": 10.0, "precip": 650.0, "soil_depth": 1.0}]
    vals = {rule: SyntheticGround.sites(sites, patches=1, forclim_draw=rule).forcing(range(1))["aet_pet_tm"][0, :, 0, 1]
            for rule in water.DRAW_RULES}
    assert vals["stabilize"][0] > vals["forclim"][0] + 0.15
    np.testing.assert_array_equal(vals["stabilize"][1], vals["forclim"][1])
    assert vals["full_access"][1] > vals["forclim"][1] + 0.05

    with pytest.raises(ValueError, match="unknown forclim_draw"):
        SyntheticGround.sites(sites, patches=1, forclim_draw="nonsense")

    # Tracked water uses cfg.forclim_draw even when the ground supplies aet_pet_tm.
    g = SyntheticGround.sites(sites, patches=1)
    g_f = {k: v[0] for k, v in g.forcing(range(1)).items()}
    np.testing.assert_array_equal(g_f["aet_pet_tm"][:, 0, 1], vals["stabilize"])
    tracked = {}
    for rule in water.DRAW_RULES:
        r = runner("bins", g, rec_kw={"ground": {"soil": "supplied", "water": "tracked"}}, forclim_draw=rule)
        rf = {k: v[0] for k, v in r.forcing(range(1)).items()}
        index = "tracked_aet_pet_tm"
        np.testing.assert_array_equal(rf[index][:, 0, 1], vals[rule].astype(rf[index].dtype))
        st = r.init_state()
        p = r.model.live(r.params)
        env = r.model._env(rf, st, np.zeros(st["frac"].shape), p)
        # With no index at all, repeated weather here gives the same one-year result.
        weather_only = {k: v for k, v in g_f.items() if k != "aet_pet_tm"}
        env_weather = r.model._env(weather_only, st, np.zeros(st["frac"].shape), p)
        np.testing.assert_allclose(env["moisture"], env_weather["moisture"], rtol=1e-6)
        tracked[rule] = np.asarray(env["moisture"])[:, 0, 1, 0]
    assert tracked["stabilize"][0] > tracked["forclim"][0] + 0.15
    np.testing.assert_allclose(tracked["stabilize"][1], tracked["forclim"][1], rtol=1e-6)
    assert tracked["full_access"][1] > tracked["forclim"][1] + 0.05

    # End-to-end tracked run on shallow soil responds to cfg.forclim_draw while deep soil matches.
    from weald.core.model import RAW

    ba_i = RAW.index("ba")
    end_ba = {}
    for rule in ("forclim", "stabilize"):
        r = runner("bins", g, rec_kw={"ground": {"soil": "supplied", "water": "tracked"}},
                   forclim_draw=rule, seed_rain=1.0, observe="row")
        _, raw, _ = r.run(range(20), seed=1)
        end_ba[rule] = np.asarray(raw[-1, :, :, ba_i]).sum(axis=-1)
    assert end_ba["stabilize"][0] > end_ba["forclim"][0]
    np.testing.assert_allclose(end_ba["stabilize"][1], end_ba["forclim"][1], rtol=1e-6)

    # Supplied water keeps the ground's supplied aet_pet_tm unchanged.
    legacy = SyntheticGround.sites(sites, patches=1, forclim_draw="forclim")
    r_sup = runner("bins", legacy)
    assert r_sup.cfg.forclim_draw == "stabilize"
    rf_sup = {k: v[0] for k, v in r_sup.forcing(range(1)).items()}
    assert "aet_pet_tm" in rf_sup
    st_sup = r_sup.init_state()
    env_sup = r_sup.model._env(rf_sup, st_sup, np.zeros(st_sup["frac"].shape), r_sup.model.live(r_sup.params))
    np.testing.assert_allclose(np.asarray(env_sup["moisture"])[:, 0, 1, 0], vals["forclim"], rtol=1e-6)

    with pytest.raises(ValueError, match="unknown forclim_draw"):
        runner("bins", g, forclim_draw="nonsense")


@pytest.mark.parametrize("wrapper", ["patched", "parted"])
def test_tracked_draw_keeps_seed_and_patch_areas(wrapper):
    from weald.bench.common import runner
    from weald.ground.parts import PartedGround
    from weald.ground.patched import Patched
    from weald.ground.synthetic import SyntheticGround

    class Seeded(SyntheticGround):
        def forcing(self, years):
            f = super().forcing(years)
            f["seed_in"] = np.ones((len(years), *self.grid.shape, 1))
            return f

    sites = [{"t_mean": 10., "precip": 850., "soil_depth": 0.1}]
    g = Seeded.sites(sites, forclim_draw="forclim")
    years = range(2)
    expected = SyntheticGround.sites(sites, forclim_draw="stabilize").forcing(years)
    patches = (Patched if wrapper == "patched" else PartedGround)(g, 2)
    r = runner("bins", patches, rec_kw={"ground": {"soil": "supplied", "water": "tracked"}})
    f = r.forcing(years)
    np.testing.assert_array_equal(f["seed_in"], g.forcing(years)["seed_in"])
    np.testing.assert_allclose(f["site_fraction"], np.repeat(expected["site_fraction"], 2, -1) / 2)
    np.testing.assert_allclose(f["tracked_aet_pet_tm"], np.repeat(expected["aet_pet_tm"], 2, -1))
    assert "aet_pet_tm" in g.forcing(years)


@pytest.mark.parametrize("rule", water.DRAW_RULES)
def test_tracked_water_with_legacy_ground(monkeypatch, rule):
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround

    g = SyntheticGround.sites([{"t_mean": 10., "precip": 120., "soil_depth": 1.}], patches=1)
    # Like LandsimGround, supply a climate index independent of the requested draw.
    fields = g.forcing(range(1))
    fields["aet_pet_tm"] = np.full_like(fields["aet_pet_tm"], 0.25)
    monkeypatch.setattr(g, "forcing", lambda years: fields)
    r = runner("bins", g, rec_kw={"ground": {"soil": "supplied", "water": "tracked"}}, forclim_draw=rule)
    f = {k: v[0] for k, v in r.forcing(range(1)).items()}
    st = r.init_state()
    args = (f, st, np.zeros(st["frac"].shape), r.model.live(r.params))
    if rule == "forclim":
        np.testing.assert_array_equal(r.model._env(*args)["moisture"], 0.25)
    else:
        with pytest.raises(ValueError, match=f"forclim_draw={rule!r}"):
            r.model._env(*args)


def test_tracked_draw_keeps_previous_dry_year():
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround

    sites = [{"t_mean": 10., "precip": 120., "soil_depth": 1.}]
    g = SyntheticGround.sites(sites, patches=1)
    f = g.forcing(range(1))
    weather = [f[k][0, 0, 0][None, :] for k in ("pr", "pet", "tas")]
    reset = water.forclim_bucket(*weather, water.AWC_PER_M, years=1)
    previous = f["aet_pet_tm"][0, 0, 0, 1]
    assert reset > previous + 0.1  # A full January bucket would mask last year's drought.
    for options in ({}, {"forclim_draw": "forclim"}):
        r = runner("bins", g, rec_kw={"ground": {"soil": "supplied", "water": "tracked"}}, **options)
        rf = {k: v[0] for k, v in r.forcing(range(1)).items()}
        st = r.init_state()
        env = r.model._env(rf, st, np.zeros(st["frac"].shape), r.model.live(r.params))
        moisture = np.asarray(env["moisture"])[0, 0, 1]
        np.testing.assert_array_equal(moisture, np.full_like(moisture, previous))


def test_forclim_draw_reaches_tile_ground(monkeypatch):
    from weald.bench.common import runner
    from weald.ground import tiles

    tas = monthly_tas(np.full((2, 2), 10.0), np.full((2, 2), 6.5))
    pet = water.thornthwaite(tas, np.full((2, 2), 52.0))
    pr = np.full((2, 2, 12), 700.0 / 12.0)
    frac = np.broadcast_to(np.array([0.0, 0.5, 0.5]), (2, 2, 3)).copy()
    depth = np.broadcast_to(np.array([0.0, 1.0, 0.1]), (2, 2, 3)).copy()
    fields = {
        "elevation": np.zeros((2, 2)), "land_fraction": np.ones((2, 2)),
        "soil_depth": np.ones((2, 2)), "base_status": np.full((2, 2), 0.5),
        "tas": tas, "pr": pr, "pet": pet,
        "site_fraction[class]": frac, "soil_depth[class]": depth,
        "base_status[class]": np.full((2, 2, 3), 0.5),
    }
    classes = [
        {"name": "water", "wetness": 1.0, "treeless": True, "flood_days": 365.0, "soil_depth": None, "scour": 0.0},
        {"name": "deep", "wetness": 0.1, "treeless": False, "flood_days": 0.0, "soil_depth": None, "scour": 0.0},
        {"name": "shallow", "wetness": 0.1, "treeless": False, "flood_days": 0.0, "soil_depth": None, "scour": 0.0},
    ]
    manifest = {
        "res": 1000.0,
        "box": {"y0": 0, "x0": 0, "NY": 2, "NX": 2},
        "fields": {k: {"status": "present"} for k in fields},
        "classes": classes,
    }
    monkeypatch.setattr(tiles, "read_box", lambda *a, **kw: (fields, manifest))

    vals = {rule: tiles.TileGround("unused", (0, 0, 2000, 2000), forclim_draw=rule).forcing(range(1))["aet_pet_tm"][0]
            for rule in water.DRAW_RULES}
    assert np.all(vals["stabilize"][..., 2] > vals["forclim"][..., 2] + 0.10)
    np.testing.assert_array_equal(vals["stabilize"][..., 1], vals["forclim"][..., 1])
    assert np.all(vals["full_access"][..., 1] > vals["forclim"][..., 1] + 0.05)

    # Humber changes the cached riverbank index before asking for forcing.
    edited = tiles.TileGround("unused", (0, 0, 2000, 2000), forclim_draw="stabilize")
    np.testing.assert_array_equal(edited._year()["aet_pet_tm"], vals["stabilize"])
    edited._year()["aet_pet_tm"][..., 2] = 0.25
    edited.forcing_with_draw(range(1), "full_access")
    np.testing.assert_array_equal(edited.forcing(range(2))["aet_pet_tm"][..., 2], 0.25)

    # Tracked water on a default TileGround also honours cfg.forclim_draw on shallow soil.
    tg = tiles.TileGround("unused", (0, 0, 2000, 2000))
    np.testing.assert_array_equal(tg.forcing(range(1))["aet_pet_tm"][0], vals["stabilize"])
    tracked = {}
    for rule in ("forclim", "stabilize"):
        r = runner("bins", tg, rec_kw={"ground": {"soil": "supplied", "water": "tracked"}}, forclim_draw=rule)
        rf = {k: v[0] for k, v in r.forcing(range(1)).items()}
        st = r.init_state()
        env = r.model._env(rf, st, np.zeros(st["frac"].shape), r.model.live(r.params))
        tracked[rule] = np.asarray(env["moisture"])[..., 0]
    assert np.all(tracked["stabilize"][..., 2] > tracked["forclim"][..., 2] + 0.10)
    np.testing.assert_allclose(tracked["stabilize"][..., 1], tracked["forclim"][..., 1], rtol=1e-6)

    with pytest.raises(ValueError, match="unknown forclim_draw"):
        tiles.TileGround("unused", (0, 0, 2000, 2000), forclim_draw="nonsense")
