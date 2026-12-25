import jax.numpy as jnp
import numpy as np
import pytest

from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround
from weald.taxa.library import load


def _r(**kw):
    g = SyntheticGround.sites([{}], patches=1)
    return runner("bins", g, lib=load("british15").subset(["oak", "birch"]), n_bins=10, bin_move="mean", **kw)


def _even_stands(r):
    st = r.init_state()
    C = st["frac"].shape[-1]
    frac = jnp.full(st["frac"].shape, 1.0 / C)
    st = st | {"frac": frac}
    st, _ = r.plant(st, "oak", np.full(frac.shape, 50.0), 1.8)
    return st


def test_sheltered_stands_lose_their_bite_to_open_ones_and_the_cell_keeps_its_share():
    r = _r(browse_shelter="full")
    st = _even_stands(r)
    C, T = st["frac"].shape[-1], r.model.T
    if C < 2:
        pytest.skip("one stand a cell")
    cover = jnp.zeros(st["frac"].shape).at[..., 0].set(1.0)
    b = jnp.full(st["frac"].shape + (T,), 0.4)
    f = {"bramble_cover": cover, "browse_lost": b, "browsed": 0.5 * b, "est_scale": jnp.full(b.shape, 0.7)}
    out = r.model._shelter(st, f, r.model.live(r.params))
    bl = np.asarray(out["browse_lost"])
    assert np.allclose(bl[..., 0, :], 0.0) and (bl[..., 1:, :] > 0.4).all()
    np.testing.assert_allclose(np.asarray(out["browsed"]), 0.5 * bl, rtol=1e-6)


def test_no_bramble_moves_nothing_and_the_switch_is_named():
    r = _r(browse_shelter="half")
    st = _even_stands(r)
    T = r.model.T
    b = jnp.full(st["frac"].shape + (T,), 0.3)
    f = {"bramble_cover": jnp.zeros(st["frac"].shape), "browse_lost": b, "browsed": b, "est_scale": jnp.full(b.shape, 0.7)}
    out = r.model._shelter(st, f, r.model.live(r.params))
    np.testing.assert_allclose(np.asarray(out["browse_lost"]), 0.3, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(out["est_scale"]), 0.7, rtol=1e-6)
    with pytest.raises(ValueError, match="browse_shelter"):
        _r(browse_shelter="some")
