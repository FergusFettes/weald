"""Runner.clear and Runner.plant: the returned counts balance the stem ledger exactly."""

import numpy as np
import pytest

from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround


def stems(st):
    return float(np.asarray(st["n"]).sum())


def grown(rep, tiles=None, **kw):
    g = SyntheticGround.sites([{}, {"wetness": 0.5}], patches=4)
    run = runner(rep, g, seed_rain=1.0, **({"tiles": tiles} if tiles else {}), **kw)
    st, _, _ = run.run(range(40))
    return run, st


@pytest.mark.parametrize("rep", ["bins", "individuals"])
def test_clear_balances_the_ledger(rep):
    run, st = grown(rep)
    area = np.zeros(run.grid.shape); area[0] = 1.0; area[1, :2] = 0.5
    st2, removed = run.clear(st, area)
    assert removed.shape == run.grid.shape + (run.model.C, run.model.T)
    assert removed.min() >= 0 and removed[0].sum() > 0
    assert stems(st2) == pytest.approx(stems(st) - removed.sum(), abs=1e-9)
    assert float(np.asarray(st2["n"])[0].sum()) == 0
    assert float(np.asarray(st2["slow"])[0].sum()) == 0
    one = run.lib.names[0]
    st3, r3 = run.clear(st2, 1.0, taxa=[one])
    assert r3[..., 1:].sum() == 0
    assert stems(st3) == pytest.approx(stems(st2) - r3.sum(), abs=1e-9)


@pytest.mark.parametrize("rep", ["bins", "individuals"])
def test_plant_balances_the_ledger(rep):
    run, st = grown(rep)
    st0, _ = run.clear(st, 1.0)
    st1, added = run.plant(st0, "oak", 5.0, height=3.0)
    i = run.lib.names.index("oak")
    treeless = np.array([c.treeless for c in run.model.classes])
    frac = np.asarray(st0["frac"])
    want = 5.0 * (~treeless) * (frac > 0)
    assert np.allclose(added[..., i], want) and added.sum() == added[..., i].sum()
    assert stems(st1) == pytest.approx(stems(st0) + added.sum(), abs=1e-9)
    slow = np.asarray(st1["slow"])  # no slow-year history: counts 0, or bins' shares all in class 0
    assert float((slow[..., 1:] if rep == "bins" else slow).sum()) == 0
    st2, _, _ = run.run(range(40, 41), state=st1)
    assert stems(st2) > 0


def test_edits_on_tiled_state():
    run, st = grown("bins", tiles=(2, 2))
    st1, added = run.plant(st, "lime", 2.0)
    st2, removed = run.clear(st1, 1.0, taxa=["lime"])
    assert added.shape == removed.shape == run.grid.shape + (run.model.C, run.model.T)
    assert stems(st2) == pytest.approx(stems(st) + added.sum() - removed.sum(), abs=1e-9)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_edit_seed_above_2_31(dtype):
    g = SyntheticGround.sites([{}], patches=2)
    run = runner("bins", g, seed_rain=1.0, dtype=dtype)
    st, _, _ = run.run(range(20), seed=2**31 + 5)
    st2, removed = run.clear(st, 0.5, seed=2**31 + 7, year=3)
    assert stems(st2) == pytest.approx(stems(st) - removed.sum(), abs=1e-6)
    if dtype == "float64":  # wraps to the same draws as the uint32 value
        st3, r3 = run.clear(st, 0.5, seed=7 + 2**31, year=3)
        assert np.array_equal(removed, r3)


def test_plant_keeps_a_measured_dbh():
    from weald.processes import rates
    run, st = grown("individuals", growth_state="height", mortality_size=False)  # d0 carries the excess past the cap under height growth (size mortality carries it always)
    st0, _ = run.clear(st, 1.0)
    assert "d0" not in run.plant(st0, "pine", 1.0, height=20.0)[0]  # without a dbh, the old behaviour
    i = run.lib.names.index("pine")
    h_max = float(run.model.params0["h_max"][i])
    h = rates.H0 + rates.X_MAX * (h_max - rates.H0)
    st1, added = run.plant(st0, "pine", 1.0, height=h, dbh=80.0)
    p = run.model.live(run.params)
    hh, n, pe, _ = run.model._elements(st1, p)
    planted = np.asarray(n) > 0
    d = np.asarray(rates.stem_dbh(hh, pe))[planted]
    assert d.size == added.sum() > 0 and np.allclose(d, 80.0)
    st2, _, _ = run.run(range(40, 42), state=st1)
    hh, n, pe, _ = run.model._elements(st2, p)
    alive = np.asarray(n) > 0
    kept = alive & planted & (np.asarray(st2["d0"]) > 0)  # survivors, not recruits into freed slots
    assert kept.sum() > 0 and np.all(np.asarray(rates.stem_dbh(hh, pe))[kept] >= 80.0)
    assert np.all(np.asarray(st2["d0"])[~alive] == 0)  # freed slots hold no excess for the next recruit
    below, _ = run.plant(st0, "pine", 1.0, height=10.0, dbh=float(rates.dbh(10.0, h_max)))
    assert float(np.asarray(below["d0"]).max()) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("how", ["past_cap", "fish2010", "adams2009"])
def test_dbh_growth_options(how):
    from weald.processes import rates
    g = SyntheticGround.sites([{}], patches=2)
    run = runner("individuals", g, dbh_growth=how, growth_state="height")
    i = run.lib.names.index("pine")
    h_max = float(run.model.params0["h_max"][i])
    h = rates.H0 + rates.X_MAX * (h_max - rates.H0)
    st0, _ = run.plant(run.init_state(0), "pine", 3.0, height=h, dbh=50.0)
    p = run.model.live(run.params)
    hh, n, pe, _ = run.model._elements(st0, p)
    d0 = np.asarray(rates.stem_dbh(hh, pe))
    st1, _, _ = run.run(range(0, 1), state=st0)
    hh, n, pe, _ = run.model._elements(st1, p)
    alive = (np.asarray(n) > 0) & (np.asarray(st0["n"]) > 0)
    assert alive.sum() > 0
    inc = (np.asarray(rates.stem_dbh(hh, pe)) - d0)[alive]
    want = None if how == "past_cap" else np.asarray(rates.dd_published(d0[alive], how))
    if want is None:  # past the cap: grows, at no more than the cap rate in full light
        assert np.all(inc > 0) and np.all(inc <= float(rates.dd_at_cap(1.0, {k: v[i] for k, v in p.items()})) + 1e-9)
    else:
        assert np.allclose(inc, want)


def test_published_increments():
    from weald.processes import rates
    assert np.allclose(rates.dd_published(np.array([10.0, 20.0, 35.0, 60.0]), "fish2010"), [0.36, 0.24, 0.15, 0.12])
    d = np.array([30.0, 40.0, 50.0, 70.0])
    assert np.allclose(rates.dd_published(d, "adams2009"), np.maximum(d * (0.1308 - 0.03158 * np.log(d)), 0))
    assert float(rates.dd_published(np.array(70.0), "adams2009")) == 0.0


def test_dbh_growth_needs_individuals():
    with pytest.raises(ValueError):
        runner("bins", SyntheticGround.sites([{}], patches=2), dbh_growth="past_cap")


def test_yearly_ground_needs_chunk_1():
    g = SyntheticGround.sites([{}], patches=2)
    g.yearly = True
    with pytest.raises(ValueError, match="chunk=1"):
        runner("individuals", g)
    runner("individuals", g, chunk=1)


def test_plant_keeps_a_slender_measured_dbh():
    from weald.processes import rates
    run, st = grown("individuals", growth_state="height", mortality_size=False)
    st0, _ = run.clear(st, 1.0)
    i = run.lib.names.index("pine")
    h = 15.0
    slender = 0.6 * float(rates.dbh(np.asarray(h), float(run.model.params0["h_max"][i])))  # thinner than the allometry
    st1, added = run.plant(st0, "pine", 1.0, height=h, dbh=slender)
    hh, n, pe, _ = run.model._elements(st1, run.model.live(run.params))
    planted = np.asarray(n) > 0
    assert added.sum() > 0 and np.allclose(np.asarray(rates.stem_dbh(hh, pe))[planted], slender)
