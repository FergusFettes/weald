import numpy as np
import pytest

from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround


def test_derived_parameters_follow_their_source():
    g = SyntheticGround.sites([{"t_mean": 9.5, "precip": 550}], patches=2)
    run = runner("bins", g, seed_rain=1.0)
    p = dict(run.params)
    assert "gdd_min" not in p and "alpha_min" not in p
    base = run.run(range(60))[1][-1, ..., 0].sum()
    cold = run.run(range(60), params=p | {"kddmin94": np.full_like(p["kddmin94"], 5000.0)})[1][-1, ..., 0].sum()
    assert base > 0 and cold == 0
    with pytest.raises(ValueError, match="kddmin94"):
        run.run(range(10), params=p | {"gdd_min": p["kddmin94"]})


@pytest.mark.parametrize("key,cfg", [("h_max", {}), ("disp_m", {"dispersal": "two_dt"}), ("r", {"growth_state": "height", "bin_axis": "height"})])
def test_baked_parameters_raise(key, cfg):
    run = runner("bins", SyntheticGround.sites([{}], patches=2), seed_rain=1.0, **cfg)
    p = dict(run.params)
    with pytest.raises(ValueError):
        run.run(range(2), params=p | {key: np.asarray(p[key]) * 3.0})
    run.run(range(2), params=p | {key: np.asarray(p[key])})


def test_in_place_edit_of_run_params_raises():
    run = runner("bins", SyntheticGround.sites([{}], patches=2), seed_rain=1.0, dispersal="two_dt")
    run.params["disp_m"] = run.params["disp_m"] * 2
    with pytest.raises(ValueError):
        run.run(range(1))
