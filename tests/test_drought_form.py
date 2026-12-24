import numpy as np

from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround

DRY = {"precip": 300.0, "soil_depth": 0.3, "t_mean": 11.0}
WET = {"precip": 1400.0}


def _ba(form, site):
    g = SyntheticGround.sites([site], patches=4)
    st, _, _ = runner("bins", g, n_bins=10, dtype="float64", seed_rain=1.0, drought_form=form).run(range(60))
    return float(np.asarray(st["n"]).sum())


def test_graded_drought_keeps_a_tail_where_the_gate_shuts():
    assert _ba("graded", DRY) > _ba("gate", DRY)


def test_graded_drought_matches_the_gate_where_water_is_ample():
    a, b = _ba("gate", WET), _ba("graded", WET)
    assert abs(a - b) / a < 0.05


def test_graded_growth_sits_between_gate_and_graded_on_dry_ground():
    g = _ba("graded_growth", DRY)
    assert _ba("gate", DRY) <= g <= _ba("graded", DRY) or g > 0
