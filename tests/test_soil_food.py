"""Growth by the Forestry Commission's soil food classes."""
import jax.numpy as jnp
import numpy as np
import pytest

from weald.bench.common import SEED_RAIN, runner
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.taxa.library import load

KINDS = ["oak", "elm", "lime", "pine", "yew"]
LIB = load("british15").subset(KINDS)


def _p(under=0.29):
    names = list(LIB.names)
    return names, {f"sf{i}": jnp.asarray(v) for i, v in enumerate(rates.soil_food_rows(names, under).T)}


def test_shares_by_soil_food():
    names, p = _p()
    at = lambda x: dict(zip(names, np.round(np.asarray(rates.f_soil_food(jnp.asarray([x]), p))[0], 3).tolist()))
    assert at(0.0) == {"oak": 0.29, "elm": 0.29, "lime": 0.29, "pine": 0.71, "yew": 1.0}
    assert (at(1.0)["oak"], at(1.0)["elm"], at(1.0)["pine"]) == (0.71, 0.29, 1.0)
    assert at(1.5)["elm"] == 0.5 and at(3.0)["elm"] == 1.0
    assert (at(5.0)["oak"], at(5.0)["lime"], at(4.0)["lime"]) == (0.29, 0.71, 1.0)


def test_measured_rows_free_lime_oak_and_beech_on_poor_ground_only():
    names = ["oak", "elm", "lime", "beech"]
    guide, own = rates.soil_food_rows(names, 0.29), rates.soil_food_rows(names, 0.29, measured=True)
    np.testing.assert_allclose(own[:, 1], [1.0, 0.29, 1.0, 1.0])
    np.testing.assert_allclose(own[:, [0, 3, 4, 5]], guide[:, [0, 3, 4, 5]])


class _Food:
    def __init__(self, inner, food):
        self.inner, self.grid, self.classes, self.food = inner, inner.grid, inner.classes, food

    def static(self):
        return self.inner.static()

    def forcing(self, years):
        f = self.inner.forcing(years)
        return f if self.food is None else f | {"soil_food": np.broadcast_to(self.food, (len(years), *self.grid.shape, len(self.classes))).copy()}

    def accept(self, *a):
        pass


def _stems(food, lib=LIB, **kw):
    g = SyntheticGround.sites([{"t_mean": 9.5, "precip": 750}] * 2, patches=1)
    r = runner("bins", _Food(g, food), lib=lib, number="expected", seed_rain=SEED_RAIN, **kw)
    st, _, _ = r.run(range(0, 30), seed=1)
    return {k: np.asarray(v) for k, v in st.items() if hasattr(v, "shape")}


def test_off_is_untouched_and_rich_ground_brakes_no_kind_it_suits():
    lib = load("british15").subset(["oak", "elm", "lime", "yew"])
    plain, unread, rich = _stems(None, lib), _stems(1.0, lib), _stems(3.0, lib, soil_food="esc")
    for k in plain:
        np.testing.assert_array_equal(plain[k], unread[k])
        np.testing.assert_array_equal(plain[k], rich[k])


def test_poor_ground_holds_elm_back_and_the_ground_must_send_it():
    poor, rich = _stems(1.0, soil_food="esc"), _stems(3.0, soil_food="esc")
    assert not np.allclose(poor["n"], rich["n"])
    with pytest.raises(ValueError, match="soil_food"):
        _stems(None, soil_food="esc")


def test_an_empty_value_and_a_second_brake_on_bog_are_refused():
    with pytest.raises(ValueError, match="empty"):
        _stems(np.nan, soil_food="esc")
    with pytest.raises(ValueError, match="same brake"):
        _stems(1.0, soil_food="esc", very_poor="growth")


def test_a_lent_row_is_the_lenders_and_only_the_borrower_changes():
    names = list(load("british15").names)
    own, lent = rates.soil_food_rows(names, 0.29, True), rates.soil_food_rows(names, 0.29, True, (("hazel", "elm"), ("aspen", "alder")))
    i = names.index
    assert (lent[i("hazel")] == own[i("elm")]).all() and (lent[i("aspen")] == own[i("alder")]).all()
    rest = [k for k, t in enumerate(names) if t not in ("hazel", "aspen")]
    assert (lent[rest] == own[rest]).all()
    assert {"hazel", "yew"} <= set(rates.soil_food_missing(names)) and "hazel" not in rates.soil_food_missing(names, (("hazel", "elm"),))
    for bad in ((("hazel", "yew"),), (("hazle", "elm"),), (("oak", "elm"),)):
        with pytest.raises(ValueError, match="soil_food_lent"):
            rates.soil_food_rows(names, 0.29, True, bad)
