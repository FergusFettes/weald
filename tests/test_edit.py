"""Runner.clear and Runner.plant: the returned counts balance the stem ledger exactly."""

import numpy as np
import pytest

from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround


def stems(st):
    return float(np.asarray(st["n"]).sum())


def grown(rep, tiles=None):
    g = SyntheticGround.sites([{}, {"wetness": 0.5}], patches=4)
    run = runner(rep, g, seed_rain=1.0, **({"tiles": tiles} if tiles else {}))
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
