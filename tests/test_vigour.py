import numpy as np
import pytest

from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround
from weald.taxa.library import load

SITE = [{}]


def _dbh(sd, seed=1):
    from weald.processes import rates
    g = SyntheticGround.sites(SITE, patches=2)
    run = runner("individuals", g, lib=load("british15").subset(["pine"]), seed_rain=1.0, establishment="huber2019_shared",
                 disturbance_interval=None, vigour_sd=sd)
    st, *_ = run.run(range(25), seed=seed)
    h, n, pe, _ = run.model._elements(st, run.model.live(run.params))
    return st, np.asarray(rates.stem_dbh(h, pe))[np.asarray(n) > 0]


def test_vigour_off_keeps_no_state_and_on_spreads_trees_of_one_age():
    st0, d0 = _dbh(0.0)
    st1, d1 = _dbh(0.4)
    assert "vig" not in st0 and "vig" in st1
    v = np.asarray(st1["vig"])[np.asarray(st1["n"]) > 0]
    assert abs(v.mean()) < 0.3 and 0.6 < v.std() < 1.4
    assert d1.std() / d1.mean() > d0.std() / d0.mean()


def test_vigour_is_refused_where_trees_are_not_single():
    g = SyntheticGround.sites(SITE, patches=1)
    with pytest.raises(ValueError, match="vigour needs single trees"):
        runner("bins", g, lib=load("british15").subset(["pine"]), vigour_sd=0.3)


def test_normal_draws_stay_finite_in_float32():
    import jax.numpy as jnp
    from weald.core.model import _normal
    z = np.asarray(_normal(jnp.asarray([0.0, 1.0, 0.5], jnp.float32)))
    assert np.isfinite(z).all() and abs(z[2]) < 1e-6 and z[1] > 4
