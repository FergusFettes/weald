import jax.numpy as jnp

from weald.processes import rates


def test_warm_limit_blocks_establishment_above_kwitx():
    p = {k: jnp.asarray(v) for k, v in dict(gdd_min=0.0, alpha_min=0.0, tcmin_est=-60.0, tcmin_surv=-60.0,
                                              twmin_est=-60.0, tw_seed=-60.0, wl_tol=1.0, tcmax_est=1.0).items()}
    env = dict(t_cold=jnp.asarray(3.0), t_warm=jnp.asarray(16.0), gdd5=jnp.asarray(1500.0),
               moisture=jnp.asarray(0.9), wetness=jnp.asarray(0.0))
    assert float(rates.degree_day_drought(env, p)["est_ok"]) == 1.0
    assert float(rates.degree_day_drought(env | {"t_cold_year": jnp.asarray(3.0)}, p)["est_ok"]) == 0.0
    assert float(rates.degree_day_drought(env | {"t_cold_year": jnp.asarray(0.5)}, p)["est_ok"]) == 1.0
