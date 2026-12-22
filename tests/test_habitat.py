import jax.numpy as jnp
import numpy as np
import pytest

from weald.core import rng
from weald.ground.contract import Grid, SiteClass
from weald.ground.synthetic import SyntheticGround, monthly_tas, pet_from_tas
from weald.processes import water


def _index(precip, depth, roots):
    tas = monthly_tas(np.array([11.0]), np.array([6.0]))
    pet = pet_from_tas(tas)
    pr = np.full_like(tas, precip / 12)
    w1, w2 = water.two_layer(pr, pet, np.array([depth]))
    return water.soil_water_index(w1[:, None, None, :], w2[:, None, None, :], np.array([[depth]]),
                                  np.asarray(roots), tas[:, None, None, :], pet[:, None, None, :],
                                  pr[:, None, None, :])[0, 0]


def test_soil_water_index_rises_with_rain_and_roots():
    a, b = _index(250, 1.5, [0.5])[0], _index(900, 1.5, [0.5])[0]
    assert 0 < a < b <= 1
    shallow, deep = _index(300, 1.5, [0.3, 1.5])
    assert deep > shallow
    s1, s2 = _index(300, 0.3, [0.3, 1.5])
    assert s1 == s2  # no subsoil to reach


def test_class_fields_default_to_bundle_then_cell_and_accept_overrides():
    cls = (SiteClass("upland"), SiteClass("bank", flood_days=30, soil_depth=1.5, scour=0.02))
    g = SyntheticGround(Grid(2, 2, 10.0), soil_depth=0.7, classes=cls, site_fraction=np.array([0.9, 0.1]))
    f = g.forcing(range(1))
    assert f["soil_depth"].shape == (1, 2, 2, 2)
    np.testing.assert_allclose(f["soil_depth"][0, ..., 0], 0.7)
    np.testing.assert_allclose(f["soil_depth"][0, ..., 1], 1.5)
    np.testing.assert_allclose(f["flood_days"][0, ..., 1], 30)
    over = np.zeros((2, 2, 2))
    over[0, 0, 1] = 90
    g2 = SyntheticGround(Grid(2, 2, 10.0), classes=cls, site_fraction=np.array([0.9, 0.1]),
                         class_overrides={"flood_days": over})
    assert g2.forcing(range(1))["flood_days"][0, 0, 0, 1] == 90


def test_keyed_binomial_matches_moments():
    h = rng.element_hash(rng.cell_hash(jnp.arange(4, dtype=jnp.uint32), 1, 2, 3), (5000,))
    x = np.asarray(rng.binomial(jnp.full(h.shape, 40.0), jnp.full(h.shape, 0.1), h))
    assert abs(x.mean() - 4) < 0.1 and abs(x.var() - 3.6) < 0.3
    assert x.min() >= 0 and x.max() <= 40


def test_top_fraction_and_overlay():
    import numpy as np
    from weald.processes import water
    from weald.taxa.library import load

    pr, pet = np.full(12, 100.0), np.full(12, 50.0)
    tas = np.full(12, 10.0)
    w1, _ = water.two_layer(pr, pet, np.array(1.0))
    assert 0 < float(water.top_fraction(w1, np.array([1.0]), tas)) <= 1
    lib = load("british15+riparian")
    k = dict(zip(lib.names, lib.value("kdrtol")))
    assert k["lime"] == 0.33 and k["white_willow"] == 0.08 and len(lib.names) == 16


def test_sunlight_table_bounds():
    from weald.processes import water

    t = np.tile(np.linspace(0, 16, 12), (3, 1))
    pet = water.thornthwaite(t, np.array([45.0, 52.0, 60.0])[:, None])
    assert np.array_equal(water.sunlight(np.array([45.0]))[0], water.CLAT[0])
    assert np.array_equal(pet[1], pet[2])  # held at 50 N poleward
    for lat in (44.0, 0.0, -35.0):
        with pytest.raises(ValueError, match="45-50 N"):
            water.thornthwaite(t[:1], np.array([[lat]]))
