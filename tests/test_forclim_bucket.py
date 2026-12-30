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


@pytest.mark.parametrize("mean", [5., 8., 10.])
def test_full_access_preserves_depth_order(mean):
    tas = np.tile(monthly_tas(np.array(mean), np.arange(11)[:, None, None, None]), (2, 1))
    rain = np.arange(100, 401, 10)[:, None, None, None]
    pr = np.broadcast_to(rain / 12, (rain.size, 1, 2, 12))
    capacity = water.AWC_PER_M * np.arange(1, 151) / 100
    ratio = water.forclim_bucket(pr, water.thornthwaite(tas, 52), tas, capacity, full_access=True)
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
