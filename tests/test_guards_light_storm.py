import numpy as np
import pytest

from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround
from weald.taxa.library import load


def _r(**kw):
    return runner("bins", SyntheticGround.sites([{}], patches=1), lib=load("british15").subset(["oak"]), n_bins=10, bin_move="mean", **kw)


def test_light_budget_without_sunshine_is_refused_unless_even_light_is_named():
    with pytest.raises(ValueError, match="rsds"):
        _r(growth_budget="light").run(range(2), seed=1)
    _r(growth_budget="light", light_even=True).run(range(2), seed=1)


def test_storm_adapt_under_gales_is_refused():
    with pytest.raises(ValueError, match="storm_adapt"):
        _r(disturbance="storm", storm_rule="gales", storm_adapt=0.5)
    _r(disturbance="storm", storm_rule="lift", storm_adapt=0.5)
