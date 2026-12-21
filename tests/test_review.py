"""Regressions from the external review of v0.2."""

import numpy as np
import pytest

from weald.bench.common import recipe, runner
from weald.ground.synthetic import SyntheticGround
from weald.run import recipe as R
from weald.run.runner import make


def test_off_key_survives_yaml():
    rec = R.load("forclim-like")
    assert "off" in rec and False not in rec


def test_unknown_implementation_is_refused():
    rec = recipe("bins")
    rec["slots"] = dict(rec["slots"]) | {"growth": {"use": "nonsense"}}
    with pytest.raises(ValueError, match="nonsense"):
        make(rec, SyntheticGround.sites([{}]))


@pytest.mark.parametrize("rep", ["bins", "individuals"])
def test_no_trees_on_flooded_ground(rep):
    g = SyntheticGround.sites([{}], patches=1)
    C = len(g.classes)
    moist = np.zeros((1, 1, C)); moist[..., 1] = 1
    lake = np.zeros((1, 1, C)); lake[..., [c.treeless for c in g.classes].index(True)] = 1
    g.fraction_schedule = lambda y: moist if y < 30 else lake
    run = runner(rep, g, seed_rain=1.0)
    st, raw, _ = run.run(range(40))
    assert raw[25, ..., 0].sum() > 0
    assert float(np.asarray(st["n"]).sum()) == 0


def test_scour_and_reset_combine_as_probabilities():
    g = SyntheticGround.sites([{}], patches=1)
    C = len(g.classes)
    g.class_overrides = {"scour": np.ones((1, 1, C))}
    run = runner("bins", g, seed_rain=1.0, number="expected", disturbance_interval=3.0)
    st, raw, _ = run.run(range(10))
    assert float(np.asarray(st["n"]).min()) >= 0


def test_tiled_aggregates_match_untiled():
    g = SyntheticGround.landform("catena", n=8)
    for level in ("row", "domain"):
        a = runner("bins", g, seed_rain=0.5, observe=level).run(range(5), seed=2)[1]
        b = runner("bins", g, seed_rain=0.5, observe=level, tiles=(2, 2)).run(range(5), seed=2)[1]
        np.testing.assert_allclose(a, b, rtol=1e-12)  # sums run in tile order
    a = runner("bins", g, seed_rain=0.5).run_batch(range(5), seeds=[1, 2])[1]
    b = runner("bins", g, seed_rain=0.5, tiles=(2, 2)).run_batch(range(5), seeds=[1, 2])[1]
    np.testing.assert_array_equal(a, b)
