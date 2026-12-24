"""climate="yearly": limits defined on long-run means read a running mean of the years seen."""

import numpy as np
import pytest

from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround


def test_running_cold_mean_over_twenty_years():
    g = SyntheticGround.sites([{}], patches=2, t_sd=1.5, seed=3)
    run = runner("bins", g, seed_rain=1.0, climate="yearly")
    f1, f2 = run.forcing(range(0, 15)), run.forcing(range(15, 30))
    tc = np.concatenate([np.asarray(f1["t_cold"]), np.asarray(f2["t_cold"])])
    t20 = np.concatenate([np.asarray(f1["t_cold20"]), np.asarray(f2["t_cold20"])])
    for y in (0, 7, 19, 25, 29):
        assert np.allclose(t20[y], tc[max(0, y - 19):y + 1].mean(0))
    again = np.asarray(run.forcing(range(0, 3))["t_cold20"])  # a fresh run starts afresh
    assert np.allclose(again[0], tc[0])


def test_average_form_is_the_default_and_unchanged():
    g = SyntheticGround.sites([{}], patches=2)
    a = runner("bins", g, seed_rain=1.0).run(range(20), seed=1)[1]
    b = runner("bins", g, seed_rain=1.0, climate="average").run(range(20), seed=1)[1]
    c = runner("bins", g, seed_rain=1.0, climate="yearly").run(range(20), seed=1)[1]
    assert np.array_equal(a, b) and np.array_equal(a, c)  # constant climate: the mean is the year


def test_switches_reach_the_limits():
    g = SyntheticGround.sites([dict(t_mean=7.5)], patches=4, t_sd=1.5, seed=3)
    # weald's entry (seed term not saturated), the old warmth limits and age mortality, under which lime stands at
    # 7.5 C within 120 years, so a change in seed set reaches the stand
    run = lambda **kw: runner("bins", g, seed_rain=1.0, establishment="weald", gdd_scale="forclim", mortality_size=False, **kw).run(range(120), seed=1)[1]  # noqa: E731
    avg, yearly, year_seed = run(), run(climate="yearly"), run(climate="yearly", seed_warmth="year")
    assert not np.array_equal(avg, yearly)
    assert not np.array_equal(yearly, year_seed)


class _WithTx:
    def __init__(self, g, tx):
        self.g, self.tx = g, tx

    def __getattr__(self, k):
        return getattr(self.g, k)

    def forcing(self, years):
        f = self.g.forcing(years)
        return f | {"tx_flower": np.full_like(np.asarray(f["t_warm"], float), self.tx)}


def test_pigott_rule_sets_lime_seed_by_flowering_warmth():
    import jax.numpy as jnp

    from weald.processes import rates

    env = {"t_cold": jnp.asarray(5.0), "t_warm": jnp.asarray(20.0), "gdd5": jnp.asarray(2000.0),
           "moisture": jnp.asarray(1.0), "wetness": jnp.asarray(0.0)}
    p = {k: jnp.asarray([v, v]) for k, v in dict(gdd_min=0.0, alpha_min=0.0, tcmin_est=-99.0, twmin_est=-99.0,
                                                 tcmin_surv=-99.0, wl_tol=1.0).items()} | {"tw_seed": jnp.asarray([0.0, 16.5])}
    ok = lambda tx: np.asarray(rates.degree_day_drought(env | {"tx_flower": jnp.asarray(tx)}, p)["seed_ok"])  # noqa: E731
    assert ok(16.0)[0] == 1.0 and ok(16.0)[1] == pytest.approx(0.063)
    assert ok(20.0)[1] == pytest.approx(0.782) and ok(30.0)[1] == 1.0


def test_pigott_rule_needs_tx_flower():
    g = SyntheticGround.sites([{}], patches=2)
    with pytest.raises(ValueError, match="tx_flower"):
        runner("bins", g, seed_warmth="pigott").forcing(range(2))
    f = runner("bins", _WithTx(g, 18.0), seed_warmth="pigott").forcing(range(2))
    assert float(np.asarray(f["tx_flower"]).max()) == 18.0


def test_lime_crop_vanishes_in_cold_summers():
    import jax.numpy as jnp

    from weald.processes import rates

    assert float(jnp.interp(11.0, jnp.asarray(rates.LIME_TX, float), jnp.asarray(rates.LIME_P, float))) == 0.0


def test_held_chunks_carry_the_running_mean():
    """Under hold each chunk reads its first year and holds it, so the mean runs over the held values, year by year."""
    g = SyntheticGround.sites([{}], patches=2, t_sd=1.5, seed=3)
    from weald.run.runner import Runner
    base = runner("bins", g, seed_rain=1.0, climate="yearly")
    run = Runner(base.cfg, base.lib, g, chunk=5, hold=True)
    tc = np.asarray(base.forcing(range(0, 30))["t_cold"])
    held = np.repeat(tc[0::5], 5, axis=0)
    for start in range(0, 30, 5):
        t20 = np.asarray(run.forcing(range(start, start + 5))["t_cold20"])[0]
        assert np.allclose(t20, held[max(0, start - 19):start + 1].mean(0))
