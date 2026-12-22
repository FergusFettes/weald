import jax.numpy as jnp
import numpy as np
import pytest

from weald.processes import rates


def _rhs(d, h, hm, kg, gs):
    fh = gs * (1 - (h - rates.H0) / (hm - rates.H0))
    dd = max(kg * d * (1 - h / hm) / (200 * h + 100 * fh * d), 0.0)
    return dd, fh * dd


def test_dbh_increment_is_forclim_eq1():
    d, h, hm, gs, kg = 30.0, 20.0, 30.0, 0.5, 300.0
    fh = float(rates.f_h(jnp.asarray(h), hm, gs))
    assert fh == pytest.approx(gs * (1 - (h - 1.3) / (hm - 1.3)))
    want = kg * d * (1 - h / hm) / (2 * h * 100 + fh * 100 * d)  # Bugmann 1996 eq. 1, H and f_h in cm
    assert float(rates.dbh_increment(d, h, hm, fh, kg, 1.0)) == pytest.approx(want)


def test_yearly_steps_follow_the_continuous_curve():
    hm, gs = 30.0, 0.49
    kg = float(rates.kg_g1(np.array([hm]), np.array([gs]))[0])
    d, h = rates._grow_np(np.array([hm]), np.array([kg]), np.array([gs]), 100)
    y = np.array([rates.D_REC, rates.H0])
    n = 100
    for _ in range(100 * n):  # RK4, dt = 1 / n yr
        k1 = np.array(_rhs(*y, hm, kg, gs)); k2 = np.array(_rhs(*(y + k1 / (2 * n)), hm, kg, gs))
        k3 = np.array(_rhs(*(y + k2 / (2 * n)), hm, kg, gs)); k4 = np.array(_rhs(*(y + k3 / n), hm, kg, gs))
        y = y + (k1 + 2 * k2 + 2 * k3 + k4) / (6 * n)
    assert abs(d[-1, 0] / y[0] - 1) < 0.02 and abs(h[-1, 0] / y[1] - 1) < 0.02
    inc = np.diff(d[:, 0])
    peak = inc.argmax()
    assert np.all(np.diff(inc[peak:]) <= 1e-12)  # falls smoothly past the peak, no cliff
    assert inc.max() <= rates.KG_PEAK[1] + 1e-6


def test_g1_peaks_by_height_group():
    hm = np.array([25.0, 35.0]); gs = np.array([0.45, 0.45])
    kg = rates.kg_g1(hm, gs)
    d = np.linspace(rates.D_REC, 600, 60000)[:, None]
    h = rates.H0 + (hm - rates.H0) * -np.expm1(-gs * (d - rates.D_REC) / (hm - rates.H0))
    peak = np.asarray(rates.dbh_increment(d, h, hm, rates.f_h(h, hm, gs), kg, 1.0)).max(0)
    assert np.allclose(peak, rates.KG_PEAK, rtol=1e-9)
    yearly, _ = rates._grow_np(hm, kg, gs, 3000)
    assert np.allclose(np.diff(yearly, axis=0).max(0), rates.KG_PEAK, rtol=0.05)


def test_size_mortality_is_huber_eq10():
    a, k = rates.SIZE_MORT
    assert (a, k) == (0.1, 2.3)
    assert a * (0.5) ** k == pytest.approx(0.0203, abs=1e-4)


@pytest.mark.parametrize("kw", [dict(growth_state="diameter"), dict(growth_state="diameter", mortality_size=True),
                                dict(growth_state="diameter", allometry="taxon", kla_source="treepars2")])
def test_diameter_state_keeps_the_ledger(kw):
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround

    g = SyntheticGround.sites([{}], patches=4)
    run = runner("individuals", g, seed_rain=1.0, observe="domain", **kw)
    st, raw, _ = run.run(range(30))
    from weald.core.model import RAW
    raw = np.asarray(raw)
    tot = raw[..., RAW.index("stems")].sum(-1)
    rec, dead = raw[..., RAW.index("recruits")].sum(-1), raw[..., RAW.index("deaths")].sum(-1)
    assert np.array_equal(tot[1:], tot[:-1] - dead[1:] + rec[1:])
    d = np.asarray(rates.stem_dbh(st["h"], {"h_max": run.model.params0["h_max"][st["tx"]], "d0": st["d0"]}))
    live = np.asarray(st["n"]) > 0
    assert np.all(d[live] >= rates.D_REC - 1e-9)
    assert np.all(np.asarray(st["d0"])[~live] == 0)
    assert np.all(np.asarray(st["h"])[live] <= np.asarray(run.model.params0["h_max"])[np.asarray(st["tx"])[live]] + 1e-9)


def test_diameter_state_needs_individuals():
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround

    with pytest.raises(ValueError):
        runner("bins", SyntheticGround.sites([{}], patches=2), growth_state="diameter", bin_axis="height")
