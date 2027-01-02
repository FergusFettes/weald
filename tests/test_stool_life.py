"""Config.stool_life: shade takes a hazel bush's stems and crown before it takes the bush."""
from functools import cache

import jax.numpy as jnp
import numpy as np
import pytest

from weald.bench.common import boxes_runner, taxa
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates


@cache
def _wood(life, top="oak", years=60, **site):
    """Hazel bushes of 12 cm planted under closed trees: the share left, their mean width and height."""
    g = SyntheticGround.sites([{"t_mean": 9.5, "precip": 900.0} | site] * 3, patches=1, cell_m=30.0)
    r = boxes_runner(g, lib=taxa(["beech", "hazel", "oak", "alder"]), young_end="middle", seedling_end="lowland", drought_slopes=g.pet_form, light_even=True, bog="none",
                     changes={"disturbance": "none", "exposure_height": False, "esc_climate": False} | ({"stool_life": life} if life else {}), seed_rain=0.0)
    st = r.init_state(0)
    full = np.ones(st["frac"].shape)
    if top:
        st, _ = r.plant(st, top, 30.0 * full, 20.0, dbh=28.0, seed=1)
    st, _ = r.plant(st, "hazel", 20.0 * full, 4.5, dbh=12.0, seed=1)
    st, _, _ = r.run(range(years), state=st, seed=1)
    i = r.lib.names.index("hazel")
    on = (np.asarray(st["n"]) > 0) & (np.asarray(st["tx"]) == i)
    h = np.asarray(st["h"])[on]
    w = np.asarray(rates.dbh(h, float(np.asarray(r.model.params0["h_max"])[i]))) + np.asarray(st["d0"])[on]
    big = w >= rates.STOOL_LIFE_D - 0.01
    return big.sum() / 60, w[big].mean() if big.any() else 0.0, h[big].mean() if big.any() else 0.0


def test_shade_cuts_the_bush_and_keeps_it():
    off, on = _wood(None), _wood("middle")
    assert on[0] > 2 * off[0]
    assert rates.STOOL_LIFE_D - 0.01 <= on[1] < 12.0 and on[2] < 4.5


def test_beech_is_worse_for_it_than_oak():
    assert _wood("middle", "beech")[0] < _wood("middle", "oak")[0]


def test_the_ends_lie_either_side_of_the_middle():
    low, mid, high = (_wood(k)[0] for k in ("low", "middle", "high"))
    assert low < mid <= high


def test_dark_kills_the_bush_at_last():
    L = jnp.array([0.005, 0.02, 0.03, 0.1])
    mid, high = (np.asarray(rates.stool_dark_hz(L, rates.STOOL_LIFE[k], 0.05, 10.0)) for k in ("middle", "high"))
    assert (mid[:2] >= 0.05).all() and (mid[2:] == 0).all() and high[0] >= 0.05 and (high[1:] == 0).all()


def test_shedding_stops_at_the_smallest_bush_and_leaves_thinner_ones():
    d, h = rates.stool_shed(jnp.array([20.0, 6.1, 3.0, 20.0]), jnp.array([6.0, 3.0, 2.0, 6.0]), jnp.array([0.2, 0.2, 0.2, 0.0]))
    np.testing.assert_allclose(d, [20 * np.exp(-0.1), 6.0, 3.0, 20.0], rtol=1e-6)
    assert h[0] < 6.0 and h[2] == 2.0 and h[3] == 6.0


def test_ground_that_will_not_grow_it_still_kills_it():
    assert _wood("high", None, precip=250.0, soil_depth=0.2)[0] < 0.2


def test_refuses_an_unknown_end():
    with pytest.raises(ValueError, match="stool_life"):
        _wood("most")
