import jax.numpy as jnp
import numpy as np
import pytest

from weald.processes import rates


def _seed(bc, gdd):
    T = 2
    env = {k: jnp.full((1, T), v) for k, v in (("t_cold", 0.0), ("t_warm", 16.0), ("gdd5", gdd), ("moisture", 1.0), ("wetness", 0.0))}
    p = {k: jnp.asarray(v) for k, v in (("gdd_min", [720.0] * T), ("alpha_min", [0.1] * T), ("tcmin_est", [-30.0] * T), ("tcmin_surv", [-40.0] * T),
                                         ("twmin_est", [0.0] * T), ("tw_seed", [0.0] * T), ("wl_tol", [1.0] * T), ("tcmax_est", [99.0] * T), ("bc_f", bc))}
    return np.asarray(rates.degree_day_drought(env, p)["seed_ok"])[0]


def test_beech_seed_falls_by_its_end_a_step_below_the_start_and_never_rises():
    for end, f in rates.BEECH_COLD.items():
        np.testing.assert_allclose(_seed([f, 1.0], rates.BEECH_COLD_W0 - rates.BEECH_COLD_STEP), [f, 1.0], rtol=1e-6)
        np.testing.assert_allclose(_seed([f, 1.0], rates.BEECH_COLD_W0 - 2 * rates.BEECH_COLD_STEP), [f * f, 1.0], rtol=1e-6)
        np.testing.assert_allclose(_seed([f, 1.0], rates.BEECH_COLD_W0 + 500), [1.0, 1.0])


def test_the_switch_reaches_beech_alone_and_is_named():
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.taxa.library import load
    g, lib = SyntheticGround.sites([{}], patches=1), load("british15").subset(["beech", "birch"])
    assert list(np.asarray(runner("bins", g, lib=lib).model.params0["bc_f"])) == [1.0, 1.0]
    m = runner("bins", g, lib=lib, beech_cold="steep").model
    assert dict(zip(m.taxa, np.asarray(m.params0["bc_f"]).tolist())) == {"beech": 0.71, "birch": 1.0}
    with pytest.raises(ValueError, match="beech_cold"):
        runner("bins", g, lib=lib, beech_cold="middle")
