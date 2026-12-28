"""Card 2 takes its rules by name, and gives 'boxes' every ground field it asks for."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "checks"))
import card2  # noqa: E402

SITE = {"t_mean": 8.5, "precip": 1000.0}


def test_rules_and_ends_are_named():
    with pytest.raises(ValueError):
        card2.looks(["beech"], [SITE], (1,), rules="box")
    with pytest.raises(ValueError):
        card2.looks(["beech"], [SITE], (1,), rules="boxes", young_end="low")
    with pytest.raises(ValueError):
        card2.looks(["beech"], [SITE], (1,), young_end="low")


def test_boxes_gives_a_row_a_look_for_each_site():
    a = card2.looks(["birch", "pine"], [SITE, SITE | {"precip": 800.0}], (1, 30), seed=1, rules="boxes", young_end="high", seedling_end="lowland")
    assert [x.shape for x in a] == [(2, 6), (2, 6)]
    for x in a:
        _, n, dq, _, *kinds = x[-1]
        assert n > 0 and np.isclose(sum(kinds), n * np.pi * (dq / 200) ** 2)
