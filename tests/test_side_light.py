"""Side light: stands swap light with their neighbours. Off it is not there; on, equal stands keep theirs and none is made or lost."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from weald.bench.common import runner
from weald.core.model import RAW
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.processes.registry import get

N = rates.N_LAYERS


def near(edges="closed", tiles=None):
    r = runner("individuals", SyntheticGround.landform("flat", n=4, cell_m=100.0), edges=edges, tiles=tiles, patch_m2=900.0, slots=256, seed_rain=0.0)
    return r.model._near


def woods(shape, seed=0):
    """Leaf by layer of made-up stands, each with up to four heights."""
    rng = np.random.default_rng(seed)
    t = np.zeros((*shape, N))
    for i in np.ndindex(*shape):
        for _ in range(rng.integers(0, 5)):
            t[(*i, rng.integers(1, 30))] += rng.uniform(0.1, 1.5)
    return t


@pytest.mark.parametrize("edges", ["closed", "wrapped"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_light_is_kept_with_unequal_areas_edges_and_bare_ground(edges, dtype):
    rng = np.random.default_rng(1)
    bare = np.array([0.0, 0.0, 1.0])
    t = woods((7, 5, 3)) * (1 - bare)[:, None]
    share = rng.dirichlet(np.ones(3), (7, 5)) * rng.uniform(0.3, 1.0, (7, 5, 1))
    with jax.enable_x64(dtype == "float64"):
        a = lambda x: jnp.asarray(x, dtype)  # noqa: E731
        mid, floor, caught = rates.swap_light(a(t @ rates.LEAF_SPREAD), a(share), a(bare), 30.0, near(edges))
        assert float((share * (floor + caught)).sum() / share.sum()) == pytest.approx(1.0, abs=1e-6 if dtype == "float32" else 1e-12)
        assert float(jnp.abs(floor + caught - 1).max()) > 0.05 and 0 <= float(mid.min()) and float(mid.max()) <= 1 + 1e-6


@pytest.mark.parametrize("edges", ["closed", "wrapped"])
def test_equal_stands_keep_their_light(edges):
    t = jnp.asarray(np.broadcast_to(woods((1,), seed=3), (5, 6, 1, N)) @ rates.LEAF_SPREAD, "float32")
    mid, floor, caught = rates.swap_light(t, jnp.ones((5, 6, 1), "float32"), jnp.zeros(1, "float32"), 30.0, near(edges))
    m0, f0 = get("light", "layered_beer_lambert").fn(t)
    assert np.allclose(mid, m0, atol=1e-6) and np.allclose(floor, f0, atol=1e-6) and np.allclose(caught, 1 - f0, atol=1e-6)


def test_tiles_swap_as_the_plain_grid():
    t = woods((8, 6, 2)) @ rates.LEAF_SPREAD
    share = np.random.default_rng(2).dirichlet(np.ones(2), (8, 6))
    from weald.core.spatial import tile

    whole = rates.swap_light(jnp.asarray(t), jnp.asarray(share), jnp.zeros(2), 30.0, near())
    cut = rates.swap_light(jnp.asarray(tile(t, 2, 2)), jnp.asarray(tile(share, 2, 2)), jnp.zeros(2), 30.0, near(tiles=(2, 2)))
    for a, b in zip(whole, cut):
        assert np.allclose(tile(np.asarray(a), 2, 2), b, atol=1e-6)


def test_thinner_layers_hardly_move_an_opening(monkeypatch):
    def opening(dz):
        monkeypatch.setattr(rates, "LAYER_M", dz)
        z = np.arange(int(48 / dz)) * dz
        on = np.where((z >= 10) & (z < 20), 2.5 * dz / 10, 0.0)
        t = np.broadcast_to(on, (9, 9, 1, z.size)).copy()
        t[4, 4] = 0
        return float(rates.swap_light(jnp.asarray(t), jnp.ones((9, 9, 1)), jnp.zeros(1), 30.0, near())[1][4, 4, 0])

    assert opening(0.5) == pytest.approx(opening(1.0), abs=0.01) and 0.32 < opening(1.0) < 0.42


KW = dict(seed_rain=1.0, dispersal="two_dt", patch_m2=900.0, slots=256, growth_budget="light", light_even=True, observe_light=True)


def test_compact_equals_dense():
    g = SyntheticGround.landform("island", n=10, cell_m=100.0)
    a, b = (runner("individuals", g, side_light="swap", compact=c, **KW).run(range(25), seed=3) for c in (False, True))
    assert a[1][..., 0].sum() > 0
    wooded = np.asarray([not c.treeless for c in g.classes])  # the compact step reports no floor on treeless ground
    assert np.allclose(np.asarray(a[1])[..., wooded, :, :], np.asarray(b[1])[..., wooded, :, :], rtol=1e-9, atol=1e-9)
    off = runner("individuals", g, **KW).run(range(25), seed=3)
    assert not np.array_equal(off[1][..., RAW.index("ba")], a[1][..., RAW.index("ba")])


def test_settings_that_do_nothing_are_refused():
    g = SyntheticGround.sites([{}], patches=1)
    for kw in (dict(side_light="on"), dict(side_b=2.0), dict(side_ground=1.0), dict(side_light="swap", patch_m2=None)):
        with pytest.raises(ValueError, match="side_"):
            runner("individuals", g, **{"patch_m2": 900.0, "slots": 256} | kw)
