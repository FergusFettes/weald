import jax.numpy as jnp
import numpy as np
import pytest

from weald.processes import rates

ROOM = 0.15


def _rate(offer, ok, fit, light=(0.8, 0.8)):
    return np.asarray(rates.shared_room(jnp.asarray(offer, float), jnp.asarray(light, float), jnp.asarray(ok, float), ROOM, fit)[0])


def test_one_kind_with_thick_seed_cut_to_three_tenths_enters_three_tenths():
    full, cut = _rate([50.0], [1.0], "outside", (0.8,)), _rate([50.0], [0.3], "outside", (0.8,))
    assert cut[0] == pytest.approx(0.3 * full[0]) and _rate([50.0], [0.3], "inside", (0.8,))[0] > 0.95 * full[0]  # inside the room refills


def test_two_cut_alike_enter_three_tenths_of_the_sum_and_a_barred_one_leaves_the_other_alone():
    full, cut = _rate([30.0, 20.0], [1.0, 1.0], "outside"), _rate([30.0, 20.0], [0.3, 0.3], "outside")
    assert cut.sum() == pytest.approx(0.3 * full.sum())
    alone = _rate([30.0], [1.0], "outside", (0.8,))
    assert _rate([30.0, 20.0], [1.0, 0.0], "outside") == pytest.approx([alone[0], 0.0])


def test_unhindered_it_is_todays_to_the_bit_and_order_tells_nothing():
    o, ok, li = [30.0, 2.0, 0.5], [1.0, 1.0, 1.0], (0.9, 0.4, 0.6)
    assert np.array_equal(_rate(o, ok, "outside", li), _rate(o, ok, "inside", li))
    o2, ok2 = [30.0, 2.0, 0.5], [0.3, 1.0, 0.7]
    a = _rate(o2, ok2, "outside", li)
    b = _rate(o2[::-1], ok2[::-1], "outside", li[::-1])[::-1]
    assert a == pytest.approx(b)
