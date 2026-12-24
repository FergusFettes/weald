import numpy as np
import pytest

from weald.processes import rates


# pine's table passes its library h_max (31.1 m at 100 yr against 30), hence its wider miss
@pytest.mark.parametrize("taxon,h_max,tol", [("pine", 30.0, 2.5), ("oak", 35.0, 0.5), ("beech", 40.0, 1.5), ("birch", 25.0, 2.0),
                                             ("hazel", 8.0, 0.2)])
def test_fit_follows_its_table(taxon, h_max, tol):
    ages, hs = rates.TOP_HEIGHT_TABLES[rates.TOP_HEIGHT_OWN[taxon]]
    b, c = rates.fit_top_height(ages, hs, h_max)
    fit = h_max * (1 - np.exp(-b * np.asarray(ages))) ** c
    assert np.abs(fit - np.asarray(hs)).max() < tol


def test_height_form_retraces_the_curve():
    b, c, hm = 0.0204, 1.11, 35.0
    t0 = -np.log(1 - (rates.H0 / hm) ** (1 / c)) / b
    h, dt = rates.H0, 0.01
    for _ in range(int(40 / dt)):
        h = h + float(rates.top_height_dh(h, hm, b, c)) * dt
    assert h == pytest.approx(hm * (1 - np.exp(-b * (t0 + 40))) ** c, rel=1e-2)


def test_hazel_lag_slows_the_seedling():
    hm = np.array([8.0])
    b0, c0 = rates.top_height_params(["hazel"], hm, 0.0)
    b3, c3 = rates.top_height_params(["hazel"], hm, 3.0)
    assert float(rates.top_height_dh(2.0, 8.0, b3[0], c3[0])) < float(rates.top_height_dh(2.0, 8.0, b0[0], c0[0]))
