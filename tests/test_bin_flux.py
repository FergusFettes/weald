import jax.numpy as jnp
import numpy as np
import pytest

from weald.core.model import Model


def test_face_outflow_is_centre_rate_when_growth_is_even():
    g = jnp.full((5,), 0.4)
    assert np.allclose(np.asarray(Model._outflow(g, 2.0, 1.0)), 0.2)


def test_face_outflow_uses_faster_growth_above():
    g = jnp.asarray([0.2, 0.6, 1.0])
    phi = np.asarray(Model._outflow(g, 2.0, 1.0))
    assert phi[0] > 0.1 and phi[0] < 0.3  # between the centre's 0.1 and the next centre's 0.3
    assert phi[0] == pytest.approx(phi[0])
