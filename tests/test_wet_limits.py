import jax.numpy as jnp
import numpy as np
import pytest

from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates

SITES = [{"t_mean": 9.0, "precip": 900.0}]


class _Water:
    def __init__(self, g, depth):
        self.g, self.depth = g, depth

    def __getattr__(self, k):
        return getattr(self.g, k)

    def forcing(self, years):
        f = self.g.forcing(years)
        sf = np.asarray(f["site_fraction"])
        return f | {"water_depth": np.full(sf.shape + (12,), self.depth)}


def test_limits_follow_the_waterlogging_scale():
    lim = np.asarray(rates.wet_limit_sat(jnp.asarray([0.0, 0.25, 0.5, 0.75, 1.0])))
    np.testing.assert_allclose(lim, [3.0, 10.5, 30.0, 183.0, 365.0], rtol=1e-6)


def test_dry_ground_is_the_old_rule():
    g = _Water(SyntheticGround.sites(SITES, patches=2), 5.0)
    a = runner("bins", g, seed_rain=1.0).run(range(15), seed=1)[1]
    b = runner("bins", g, seed_rain=1.0, wet_rule="limits").run(range(15), seed=1)[1]
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-12)


@pytest.mark.parametrize("lib,taxon,enters", [("british15", "beech", False), ("riparian", "white_willow", True)])
def test_a_high_water_table_bars_intolerant_seedlings(lib, taxon, enters):
    from weald.taxa.library import load
    g = _Water(SyntheticGround.sites(SITES, patches=2), 0.1)
    raw = runner("bins", g, lib=load(lib).subset([taxon]), seed_rain=1.0, wet_rule="limits").run(range(15), seed=1)[1]
    assert (np.asarray(raw)[..., 0].sum() > 0) == enters


def test_full_hazard_when_drowned_all_season_for_any_taxon():
    p = {"wl_tol": jnp.asarray([0.0, 0.725]), "flood_lim": jnp.asarray([3.5, 180.0])}  # beech-like, alder-like
    wd = jnp.zeros((1, 12))
    over, beyond = rates.wet_stress(wd, jnp.zeros(1), 0.3, p, "season")
    np.testing.assert_allclose(np.asarray(beyond), 1.0)
    _, b2 = rates.wet_stress(wd, jnp.zeros(1), 0.3, p, "double")
    assert float(b2[0, 1]) < 0.5  # alder cannot reach twice its limit within one season
