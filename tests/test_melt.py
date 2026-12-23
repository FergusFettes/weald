import numpy as np
import pytest

from weald.processes import water


def test_forclim_melt_is_the_old_rule():
    t = np.array([-3.0, 0.0, 4.0, 6.0])
    old = np.where(t < water.TM_DTT, np.maximum(water.MELT_ALPHA * (t - water.T_SNOW) * 30.5, 0.0), np.inf)
    assert np.array_equal(water.thaw(t), old)


def test_degree_day_melt_thaws_some_snow_below_zero_and_less_under_canopy():
    t = np.array([-4.0, 0.0, 6.0])
    m = water.thaw(t, 0.0, "degree_days")
    assert 0 < m[0] < m[1] < m[2]
    assert m[1] == pytest.approx(water.MELT_OPEN * water.DAY_SPREAD / np.sqrt(2 * np.pi) * 30.5)
    assert (water.thaw(t, 0.5, "degree_days") < m).all()
    with pytest.raises(ValueError):
        water.thaw(t, 0.0, "nonsense")
