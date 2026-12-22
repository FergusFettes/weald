import math

import numpy as np
import pytest

from weald.bench import convergence, invariants
from weald.bench.common import Collector, taxa
from weald.core import rng
from weald.ground.contract import Grid, SiteClass
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.run import recipe as R
from weald.run.runner import make


def _passed(col):
    judged = [r for r in col.results if r.passed is not None or r.status == "failed"]
    bad = [(r.suite, r.case, r.value, r.note) for r in judged if not r.passed]
    assert not bad, bad
    return judged


def test_taxa_keep_sources_and_label_priors():
    lib = taxa()
    assert len(lib.names) == 15
    assert lib.taxa["lime"]["tw_seed"]["src"].startswith("from pigott1981tilia")
    assert lib.taxa["oak"]["h_max"]["method"] == "prior"
    for t in lib.taxa.values():
        for v in t.values():
            assert v["method"] in ("prior", "sourced", "derived") and v["src"]


def test_recipe_checks():
    rec = R.load("forclim-like")
    rep = R.check(rec, taxa())
    assert rep["errors"] == []
    assert "oak" not in rep["priors"]["max_age"] and "holly" in rep["priors"]["max_age"]
    bad = dict(rec, slots=dict(rec["slots"], growth="carbon_balance"))
    assert any("carbon_balance" in e for e in R.check(bad, taxa())["errors"])


def test_draws_depend_only_on_key():
    g = np.arange(12, dtype=np.uint32).reshape(3, 4)
    a = rng.element_hash(rng.cell_hash(g, 3, 7, 1), (2, 5))
    b = rng.element_hash(rng.cell_hash(g[1:, 2:], 3, 7, 1), (2, 5))
    np.testing.assert_array_equal(np.asarray(a)[1:, 2:], np.asarray(b))
    u = np.asarray(rng.uniform(a))
    assert 0 < u.min() and u.max() < 1


def test_logistic_binding_hits_canopy_year():
    lib = taxa()
    p = rates.bind(lib.arrays(rates.BOUND_TRAITS))
    h = rates.logistic_height(lib.value("canopy_yr"), p["h_max"], p["r"])
    np.testing.assert_allclose(h, np.minimum(15, 0.8 * p["h_max"]))


@pytest.mark.parametrize("rep", ["bins", "individuals"])
def test_open_site_classes(rep):
    cls = (SiteClass("upland", 0.1), SiteClass("riparian", 0.6), SiteClass("lake", 1.0, treeless=True))
    g = SyntheticGround(Grid(1, 3, 30.0), classes=cls, site_fraction=np.array([0.9, 0.05, 0.05]))
    run = make(R.load("forclim-like") | {"representation": rep}, g, seed_rain=1.0)
    _, raw, area = run.run(range(40))
    df = run.table(raw, area, range(40))
    assert set(df["cls"]) == {"upland", "riparian", "lake"}
    assert df[df["cls"] == "lake"]["stems_ha"].max() == 0
    assert df[df["cls"] == "riparian"]["stems_ha"].max() > 0


def test_invariants_quick():
    col = Collector()
    invariants.run_all(col, quick=True)
    invariants.no_negative(col)
    assert len(_passed(col)) >= 14


def test_convergence_quick():
    col = Collector()
    for f in (convergence.bins_limit, convergence.individual_growth, convergence.spread):
        f(col, quick=True)
    _passed(col)


def test_combine_rules_light_inside():
    import jax.numpy as jnp
    from weald.processes.rates import combine, optimum_times_reduction

    fs = [jnp.array(0.25), jnp.array(1.0), jnp.array(0.5), jnp.array(1.0)]
    assert float(combine(fs, "square_root")) == pytest.approx(0.125 ** 0.5)
    assert float(combine(fs, "cube_root")) == pytest.approx(0.5)
    assert float(combine(fs, "multiplicative")) == pytest.approx(0.125)
    assert float(combine(fs, "minimum")) == pytest.approx(0.25)
    drv = {"f_gdd": 1.0, "f_drought": 0.5, "f_wet": 1.0}
    p = {"lc": 0.0, "r": 0.1, "h_max": 30.0}
    _, r_sq = optimum_times_reduction(jnp.array(5.0), jnp.array(1.0), drv, p, "square_root")
    _, r_out = optimum_times_reduction(jnp.array(5.0), jnp.array(1.0), drv, p, "geometric_light_outside")
    assert float(r_sq) == pytest.approx(0.5 ** 0.5)
    assert float(r_out) == pytest.approx(0.5 ** (1 / 3))


def test_slow_growth_rule():
    import jax.numpy as jnp
    from weald.processes import rates

    p = {"h_max": jnp.array(30.0)}
    h = jnp.array([5.0, 5.0, 5.0, 29.5])
    g = jnp.array([0.5, 0.5, 0.001, 0.0])
    R = jnp.array([0.5, 0.05, 0.5, 0.5])
    assert list(map(bool, rates.slow_growth(h, g, R, p))) == [False, True, True, False]
    assert bool(rates.slow_growth(h, g, R, p, capped="apply")[3])
    drv = {"slow_years": jnp.array([2.0, 3.0])}
    assert list(map(float, rates.slow_growth_forclim(None, drv, p))) == [0.0, rates.STRESS_HAZARD]
    assert abs((1 - rates.STRESS_P) ** 10 - 0.0101) < 1e-4  # Bugmann 1996 p. 2059: 1 % survive 10 yr
    assert abs(1 - math.exp(-rates.STRESS_HAZARD) - rates.STRESS_P) < 1e-12
    legacy = rates.slow_growth_forclim(None, drv | {"stress_hazard": rates.STRESS_P}, p)
    assert float(legacy[1]) == rates.STRESS_P
