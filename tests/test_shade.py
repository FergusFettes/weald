import math

import jax.numpy as jnp
import numpy as np

from weald.processes import rates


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
    h = lambda L: float(rates.shade_light(0.0, {"light": jnp.asarray(L)}, {}))
    assert 1 - math.exp(-3 * h(0.05)) == np.clip(1 - math.exp(-3 * h(0.05)), 0.75, 0.95)
    assert 1 - math.exp(-3 * h(0.10)) == np.clip(1 - math.exp(-3 * h(0.10)), 0.10, 0.40)
    assert h(0.15) < 0.02 and h(1.0) < 1e-9
