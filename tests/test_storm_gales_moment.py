"""ForestGALES' stand moment stays positive however close the canopy stems stand."""

import jax.numpy as jnp
import numpy as np

from weald.processes import rates


def test_close_spacing_keeps_a_positive_moment():
    h = jnp.asarray(20.0)
    near = rates.stand_moment(h, jnp.asarray(0.3), jnp.asarray(0.3), 0.3 * h, jnp.asarray(10.0))
    wide = rates.stand_moment(h, jnp.asarray(4.0), jnp.asarray(4.0), 0.3 * h, jnp.asarray(10.0))
    assert np.isfinite(float(near)) and float(near) > 0
    assert np.isclose(float(wide), 11679.545311062317)  # ordinary spacing as before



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
            z0 = (h - d) * jnp.exp(-rates.VON_KARMAN / jnp.sqrt(r["cs"] + r["cr"] * lam) + math.log(r["cw"]) - 1 + 1 / r["cw"])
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
