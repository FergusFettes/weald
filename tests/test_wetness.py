"""Wetness per cell and class: the class value is the fallback, and a supplied field is what the step reads."""

import numpy as np
import pytest

from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround


def run(compact, wet=None):
    g = SyntheticGround.landform("catena", n=12)
    if wet is not None:
        g.class_overrides["wetness"] = wet(g)
    st, raw, area = runner("bins", g, seed_rain=1.0, compact=compact).run(range(30), seed=2)
    return raw


@pytest.mark.parametrize("compact", [False, True])
def test_class_values_supplied_per_cell_change_nothing(compact):
    same = lambda g: np.broadcast_to([c.wetness for c in g.classes], g.grid.shape + (len(g.classes),))
    assert np.array_equal(run(compact), run(compact, same))


def test_per_cell_wetness_is_read():
    soaked = lambda g: np.ones(g.grid.shape + (len(g.classes),))
    a, b = run(True), run(True, soaked)
    assert a[..., 0].sum() > 0 and not np.array_equal(a, b)
    assert np.array_equal(b, run(False, soaked))
