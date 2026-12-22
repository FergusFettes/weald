import jax.numpy as jnp
import numpy as np

from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates

SITES = [{"t_mean": 9.0, "precip": 900.0}]


def test_forclim_curves():
    f = np.asarray(rates.f_nitrogen(jnp.asarray([100.0, 40.0]), jnp.asarray([1.0, 2.0, 3.0])))
    np.testing.assert_allclose(f[0], 1 - np.exp(-np.array([0.016, 0.022, 0.016]) * (100 - np.array([2.245, 30.605, 43.973]))))
    assert f[1, 2] == 0.0 and f[1, 0] > f[1, 1] > 0


def test_off_is_unchanged_and_on_slows_growth():
    g = SyntheticGround.sites(SITES, patches=2)
    a = np.asarray(runner("bins", g, seed_rain=1.0).run(range(20), seed=1)[1])[-1][..., 1].sum()
    b = np.asarray(runner("bins", g, seed_rain=1.0, fertility="none").run(range(20), seed=1)[1])[-1][..., 1].sum()
    c = np.asarray(runner("bins", g, seed_rain=1.0, fertility="forclim1994").run(range(20), seed=1)[1])[-1][..., 1].sum()
    assert a == b and 0 < c < a
