"""light_foot: trees darker at the top than their kind's lowest living leaf stop growing; lighter ones grow as before."""
import jax.numpy as jnp
import numpy as np
import pytest

from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates

KINDS = ["pine", "birch", "oak", "beech", "ash", "lime"]


def test_only_the_darker_trees_stop():
    drv = {k: jnp.ones(3) for k in ("f_gdd", "f_drought", "f_wet")}
    p = {"r": jnp.ones(3), "h_max": jnp.full(3, 30.0), "kla94": jnp.full(3, 9.0)}
    h, L = jnp.full(3, 10.0), jnp.asarray([0.10, 0.21, 0.23])
    was = rates.optimum_times_reduction(h, L, drv, p, light="forclim1994")[1]
    now = rates.optimum_times_reduction(h, L, drv, p | {"light_foot": jnp.full(3, 0.22)}, light="forclim1994")[1]
    assert (np.asarray(was) > 0).all()
    assert np.asarray(now)[:2].tolist() == [0.0, 0.0] and now[2] == was[2]


def test_ends_pairs_and_kinds_without_a_figure():
    assert rates.light_foot_of(KINDS, "high").tolist() == [0.22, 0.11, 0.08, 0.017, 0.17, 0.0]
    assert rates.light_foot_of(KINDS, "low")[:2].tolist() == [0.09, 0.08]
    assert rates.light_foot_of(KINDS, (("pine", 0.15),)).tolist() == [0.15, 0, 0, 0, 0, 0]
    for bad in ("middle", (("elm", 0.1),), (("pine", 1.5),)):
        with pytest.raises(ValueError):
            rates.light_foot_of(KINDS, bad)


def test_birch_alone_takes_its_measured_leaf():
    g = SyntheticGround.sites([{}], patches=1)
    off, all_, birch = (runner("bins", g, leaf_stem=x).model for x in ("off", "forrester2017", "forrester2017_birch"))
    i = list(off.taxa).index("birch")
    rest = np.arange(off.T) != i
    for k in ("fol94_a1", "fol94_a2"):
        a, b, c = (np.asarray(m.params0[k]) for m in (off, all_, birch))
        assert c[i] == b[i] != a[i] and (c[rest] == a[rest]).all()
