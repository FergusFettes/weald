"""ForestGALES' stand moment stays positive however close the canopy stems stand."""

import jax.numpy as jnp
import numpy as np
import pytest

from weald.processes import rates


def test_close_spacing_keeps_a_positive_moment():
    h = jnp.asarray(20.0)
    near = rates.stand_moment(h, jnp.asarray(0.3), jnp.asarray(0.3), 0.3 * h, jnp.asarray(10.0))
    wide = rates.stand_moment(h, jnp.asarray(4.0), jnp.asarray(4.0), 0.3 * h, jnp.asarray(10.0))
    assert np.isfinite(float(near)) and float(near) > 0
    assert np.isclose(float(wide), 5911.472572526768, rtol=1e-6)


def test_stand_moment_and_canopy_cap_match_fgr_at_sparse_and_capped_spacing():
    import math

    r = rates.RAUPACH
    c, n = rates.DRAG_CN["pine"]
    c0 = math.log(r["cw"]) - 1 + 1 / r["cw"]

    def fgr_moment(h, s, b, depth, u10):
        # fgr R package (gammasolved_fun.R, "corrected by SH Sep 2017") with ForestGALES 2.5's lam <= 0.6 cap and Eq. 6 gust factor.
        u = u10
        for _ in range(4):
            drag = c * min(max(u, 10.0), 25.0) ** (-n)
            breadth = b * drag / 2  # canopy_breadth_fun.R
            lam_raw = 2 * breadth * depth / s**2  # lambdacapital_fun.R (= b * depth * drag / s^2)
            lam = min(lam_raw, 0.6)
            gamma = 1.0 / math.sqrt(r["cs"] + r["cr"] * (0.3 if lam_raw > 0.6 else lam_raw / 2))
            q = math.sqrt(r["cd1"] * lam)
            d = h * (1 - (1 - math.exp(-q)) / q)
            z0 = (h - d) * math.exp(-rates.VON_KARMAN * gamma + c0)
            ref = math.log(max(10.0, h - d) / z0)
            u = u10 * math.log((h - d) / z0) / ref
        gust = max(1.0611 * math.log(s / h) + 4.2, 1.0)
        return rates.F_CW * d * rates.AIR * gust * (s * rates.VON_KARMAN * u10 / ref) ** 2, lam_raw

    # Sparse (lam_raw < 0.6) and capped (lam_raw > 0.6) spacings
    sparse_args = (20.0, 4.0, 4.0, 20.0 / 3.0, 35.0 / 1.7)
    capped_args = (20.0, 2.0, 4.0, 20.0 / 3.0, 35.0 / 1.7)
    m_sparse, lam_sparse = fgr_moment(*sparse_args)
    m_capped, lam_capped = fgr_moment(*capped_args)
    assert lam_sparse < 0.6 < lam_capped
    assert np.isclose(float(rates.stand_moment(*sparse_args)), m_sparse, rtol=2e-6)
    assert np.isclose(m_sparse, 24804.9, rtol=1e-4)
    assert np.isclose(float(rates.stand_moment(*capped_args)), m_capped, rtol=2e-6)

    # _canopy_cap uses the same halved frontal area at the cap (u*/uh = sqrt(cs + cr * 0.3) ~= 0.305)
    d_cap, z0_cap = rates._canopy_cap()
    q_cap = math.sqrt(r["cd1"] * 0.6)
    d_ref = 1 - (1 - math.exp(-q_cap)) / q_cap
    u_star_over_uh = math.sqrt(r["cs"] + r["cr"] * 0.3)
    assert np.isclose(u_star_over_uh, 0.305, atol=5e-4)
    z0_ref = (1 - d_ref) * math.exp(-rates.VON_KARMAN / u_star_over_uh + c0)
    assert np.isclose(d_cap, d_ref) and np.isclose(z0_cap, z0_ref)



def test_the_stand_moment_has_no_pole_in_tall_stands_and_is_unchanged_where_the_canopy_top_is_under_d_plus_10():
    import math

    import jax.numpy as jnp
    import numpy as np

    from weald.processes import rates

    def old(h, s, b, depth, u10):  # the form before: the wind always read at d + 10
        r, u = rates.RAUPACH, u10
        for _ in range(4):
            lam = jnp.minimum(2 * (b / 2) * depth * rates._drag(u, "pine") / s**2, r["lam_max"])
            q = jnp.sqrt(r["cd1"] * lam)
            d = h * (1 - (1 - jnp.exp(-q)) / q)
            z0 = (h - d) * jnp.exp(-rates.VON_KARMAN / jnp.sqrt(r["cs"] + r["cr"] * lam / 2) + math.log(r["cw"]) - 1 + 1 / r["cw"])
            u = u10 * jnp.log((h - d) / z0) / jnp.log(10.0 / z0)
        gust = jnp.maximum(1.0611 * jnp.log(s / h) + 4.2, 1.0)
        return rates.F_CW * d * rates.AIR * gust * (s * rates.VON_KARMAN * u10 / jnp.log(10.0 / z0)) ** 2, h - d

    h = jnp.linspace(2.0, 60.0, 117)
    m = np.asarray(rates.stand_moment(h, 3.0, 3.0, rates.CROWN_FRAC * h, 20.0))
    assert np.isfinite(m).all() and (m > 0).all() and m.max() < 1e6
    was, top = (np.asarray(x) for x in old(h, 3.0, 3.0, rates.CROWN_FRAC * h, 20.0))
    np.testing.assert_allclose(m[top <= 10.0], was[top <= 10.0], rtol=2e-6)  # PHI_POLY: log(phi) by a polynomial, error 2.8e-7


def test_winter_drag_halves_open_load_but_stand_roughness_can_saturate():
    scale = jnp.array([rates.WINTER_DRAG[k] for k in ("pine", "holly", "birch")])
    args = (20.0, 4.0, 6.0, 35.0)
    np.testing.assert_allclose(rates.open_moment(*args, drag_scale=scale),
                               rates.open_moment(*args) * np.array([1, 1, 0.5]))
    sparse = rates.stand_moment(20.0, 10.0, 4.0, 6.0, 20.0, drag_scale=scale)
    assert sparse[0] == sparse[1] > sparse[2] > 0
    dense = rates.stand_moment(20.0, 1.0, 1.0, 6.0, 20.0, drag_scale=scale)
    assert dense[0] == dense[2]


def test_interior_gust_matches_fgr_and_clamps_spacing():
    # R edge_gap_gust_factor_fun(s, 1, 9, 0, fgr_constants), fgr 0636e245.
    x = jnp.array([0.01, 0.075, 0.2, 0.45, 0.8])
    expected = [11.435771981, 11.435771981, 4.949806518, 3.977705414, 3.977705414]
    np.testing.assert_allclose(rates._interior_gust(x), expected, rtol=1e-6)
    args = (20.0, 4.0, 4.0, 6.0, 25.0)
    ratio = rates.stand_moment(*args, interior=True) / rates.stand_moment(*args)
    np.testing.assert_allclose(ratio, expected[2] / (1.0611 * np.log(0.2) + 4.2), rtol=1e-6)


def test_pulse_uses_travel_time_and_stops_at_first_peak():
    h, spacing, period = 18., 4., rates.PULSE_PERIOD
    wind = jnp.array([0., 5., 10., 20., 100.])
    args = (h, spacing, spacing, h / 3, wind)
    pulse = np.asarray(rates.stand_moment(*args, period=period))
    interior = np.asarray(rates.stand_moment(*args, interior=True))
    base = np.asarray(rates.stand_moment(*args))
    assert pulse[0] == 0
    np.testing.assert_allclose(pulse[1:4], interior[1:4] * [2, 2, np.sqrt(2)], rtol=1e-6)
    assert pulse[-1] == base[-1]


@pytest.mark.parametrize("rule", ["gales_pulse", "gales_roots", "gales_edge"])
def test_mixed_stand_uses_spruce_drag_on_spruce_slots_only(rule):
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.taxa.library import load

    ground = SyntheticGround.sites([{"t_mean": 8., "precip": 1400.}], patches=1, cell_m=30.)
    lib = load("british15+british_more").subset(["pine", "spruce", "oak"])
    r = runner("individuals", ground, lib=lib, disturbance="storm", storm_rule=rule)
    m = r.model
    # Reverse the first two slots. Both sparse and closed stands see the same wind.
    tx = jnp.tile(jnp.array([1, 0, 2]), (3, 1))
    h = jnp.broadcast_to(jnp.array([12., 12., 24.])[:, None], tx.shape)
    n = jnp.ones_like(h)
    state = {"tx": tx, "h": h, "n": n, "frac": jnp.array([0.03, 1., 75 / 900])}
    _, _, pe, _ = m._elements(state, m.live(r.params))
    # Give the last stand four-metre crowns at five-metre spacing.
    pe["ca_coef"] = pe["ca_coef"].at[-1].set(4 * jnp.pi / rates.stem_dbh(h, pe)[-1]**1.5)
    spacing = jnp.sqrt(m.stand_area(state["frac"]) / 3)[:, None]
    gust = 45.
    actual = m._gales(state, h, n, pe, gust, {}, lambda x: x[:, None])
    b = 2 * jnp.sqrt(rates.crown_area(h, pe) / jnp.pi)
    depth = rates.CROWN_FRAC * h
    anchor = rates.anchorage(h, rates.stem_dbh(h, pe), pe["creg"] * rates.CREG_REF)
    for i, taxon in enumerate(("spruce", "pine", "oak")):
        if rule == "gales_edge":
            resistance = 3.589 * h * rates.stem_dbh(h, pe)**2 * .72 if taxon == "pine" else anchor
            cap = rates.open_moment(h, b, depth, gust, taxon)
            loads = rates.edge_loads(h, spacing, jnp.minimum(b, spacing), depth,
                                     gust / rates.GUST_MEAN, cap, taxon, resistance)
            expected = rates.edge_fall(*loads, 0., .25)
            np.testing.assert_allclose(actual[:, i], expected[:, i])
            continue
        period = rates.PULSE_PERIOD
        hold = 1.
        if rule == "gales_roots" and taxon in ("pine", "spruce"):
            period = 1 / (.63 * (.0766 + 3.1219 * rates.stem_dbh(h, pe) / h**2))
            if taxon == "pine":
                hold = .72
        stand = rates.stand_moment(h, spacing, jnp.minimum(b, spacing), depth,
                                   gust / rates.GUST_MEAN, taxon, period=period)
        lone = rates.open_moment(h, b, depth, gust, taxon)
        if taxon == "spruce" and rule == "gales_pulse":
            # In the tall stand the open crown limits the load.
            np.testing.assert_array_equal(stand[:, i] < lone[:, i], [True, True, False])
        expected = rates.gales_fall(jnp.minimum(stand, lone), anchor * hold)
        np.testing.assert_array_equal(actual[:, i], expected[:, i])


def test_pulse_periods_by_class_match_separate_stems():
    args = (18., 4., 4., 6., 26.)
    periods = np.array([2., 3.6, 5.])
    expected = [rates.stand_moment(*args, period=t) for t in periods]
    assert expected[0] > expected[1] > expected[2]
    np.testing.assert_allclose(rates.stand_moment(*args, period=periods), expected, rtol=1e-6)
    with np.testing.assert_raises(ValueError):
        rates.stand_moment(*args, period=np.array([2., 0.]))
