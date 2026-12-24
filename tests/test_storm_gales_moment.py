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
