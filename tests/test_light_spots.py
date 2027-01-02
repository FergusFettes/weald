"""Light uneven inside a stand (Config.light_spots)."""
import numpy as np
import pytest

import jax.numpy as jnp
from jax.scipy.special import ndtri

from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.run.boxes import BOXES
from weald.taxa.library import load

KINDS = ["oak", "ash", "alder", "hazel"]


def _wood(years=0, **kw):
    g = SyntheticGround.sites([{}] * 2, patches=2, cell_m=30.0)
    cfg = {k: v for k, v in BOXES.items() if not k.startswith(("exposure_", "esc_"))} | dict(
        slots=512, disturbance="none", disturbance_interval=None, young_end="middle", seedling_end="lowland", edges="wrapped",
        light_even=True, seed_rain=0.0, drought_slopes=g.pet_form) | kw
    r = runner("individuals", g, lib=load("british15").subset(KINDS), **cfg)
    st = r.init_state()
    for k in KINDS:
        st, _ = r.plant(st, k, np.full(st["frac"].shape, 20.0), 12.0)
    raw = None
    if years:
        st, raw, _ = r.run(range(years), state=st, seed=1)
    return r, st, raw


@pytest.mark.parametrize("c", [0.02, 0.05, 0.2, 1.0])
def test_the_spots_keep_the_stands_mean_light(c):
    z, gz, *_ = rates.spot_table(c)
    g = jnp.interp(ndtri((jnp.arange(20000) + 0.5) / 20000), jnp.asarray(z), jnp.asarray(gz))
    for L in (0.02, 0.04, 0.15, 0.6):
        assert float(rates.spot_light(jnp.asarray(L), g, c).mean()) == pytest.approx(L, rel=0.02)
    assert np.allclose(rates.spot_light(jnp.asarray(1.0), g, c), 1.0)  # open ground is even


def test_the_source_range_of_spread():
    """balandier2006: a variation coefficient of at most 45 %; the two ends by how dark those floors were."""
    for c, L in ((0.02, 0.04), (0.05, 0.15)):
        l = rates.spot_light(jnp.asarray(L), jnp.asarray(rates.spot_table(c)[3]), c)  # noqa: E741
        assert float(l.std() / l.mean()) == pytest.approx(0.45, abs=0.05)


def test_the_door_opens_for_oak_on_a_dark_floor_and_hardly_moves_for_ash():
    even, spots = _wood()[0].model, _wood(light_spots=0.05)[0].model
    floor = jnp.full((1, 1, 1), 0.037)
    a, b = (np.asarray(m._door(floor, m.live(m.params0))).ravel() for m in (even, spots))
    oak, ash = (list(even.taxa).index(k) for k in ("oak", "ash"))
    assert b[oak] > 2 * a[oak] and b[ash] == pytest.approx(a[ash], rel=0.1)


def test_a_new_oak_stands_where_the_light_lets_it_in():
    m = _wood(light_spots=0.05)[0].model
    p, M = m.live(m.params0), 4000
    oak = list(m.taxa).index("oak")
    u = jnp.asarray((np.arange(M) + 0.5) / M)[None, None, None]
    tx = jnp.full(u.shape, oak)
    z = m._enter_spots(tx, jnp.full((1, 1, 1), 0.037), p, u)
    lit = rates.spot_light(jnp.asarray(0.037), jnp.interp(z, *m._spots[:2]), 0.05)
    assert float(lit.min()) > float(rates.est_threshold(p)[oak])
    dark = m._enter_spots(tx, jnp.full((1, 1, 1), 1e-6), p, u)  # nothing gets in: any spot, and finite
    assert np.isfinite(np.asarray(dark)).all() and abs(float(dark.mean())) < 0.05


def test_off_keeps_no_state_and_on_changes_the_wood():
    _, st0, raw0 = _wood(20)
    _, st1, raw1 = _wood(20, light_spots=0.05)
    assert "spot" not in st0 and np.isfinite(np.asarray(raw1)).all()
    z = np.asarray(st1["spot"])[np.asarray(st1["n"]) > 0]
    assert 0.5 < z.std() < 1.5 and not np.any(np.asarray(st1["spot"])[np.asarray(st1["n"]) <= 0])
    assert not np.allclose(np.asarray(raw0), np.asarray(raw1))


def test_refused_where_trees_are_not_single():
    g = SyntheticGround.sites([{}], patches=1)
    with pytest.raises(ValueError, match="light_spots needs single trees"):
        runner("bins", g, lib=load("british15").subset(["oak"]), light_spots=0.05)
