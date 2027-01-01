"""Hand checks of experiments/toy_stand.py on made-up stands; nothing here reads the two trials."""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments"))
import toy_stand as T  # noqa: E402

KINDS = (T.PINES, T.OAKS)


@pytest.mark.parametrize("kind", KINDS)
def test_a_lone_tree_loses_no_leaf_and_catches_light_by_its_leaf(kind):
    n, d, h = np.array([1.0]), np.array([20.0]), np.array([15.0])
    foot, leaf = T.lone(kind, d, h)
    assert (h - foot) / h == pytest.approx(.9, abs=.02)
    assert T.settle(kind, n, d, h) == pytest.approx(foot)
    top, caught, dark = T.light(kind, n, d, h, foot)
    assert top == pytest.approx(1, abs=.01) and dark == 0
    assert caught == pytest.approx(kind.dim * leaf, rel=.01)


@pytest.mark.parametrize("kind", KINDS)
def test_light_caught_adds_up_to_light_lost(kind):
    n, d, h = np.array([900.0, 600, 300]), np.array([10.0, 15, 22]), np.array([11.0, 14, 16])
    foot, leaf = T.lone(kind, d, h)
    _, caught, _ = T.light(kind, n, d, h, foot)
    assert (caught * n).sum() / 1e4 == pytest.approx(1 - np.exp(-kind.dim * (leaf * n).sum() / 1e4), rel=1e-6)


@pytest.mark.parametrize("kind", KINDS)
def test_a_settled_crown_stands_where_light_falls_to_the_limit(kind):
    n, d, h = np.array([1500.0]), np.array([18.0]), np.array([16.0])
    foot = T.settle(kind, n, d, h)
    _, caught, _ = T.light(kind, n, d, h, foot)
    assert foot > T.lone(kind, d, h)[0]
    assert 1 - (caught * n).sum() / 1e4 == pytest.approx(kind.limit, abs=.1 * (1 - kind.limit))
    assert T.settle(replace(kind, shed=False), n, d, h) == pytest.approx(T.lone(kind, d, h)[0])


@pytest.mark.parametrize("pressler", (True, False))
def test_wood_made_is_wood_on_the_trunk(pressler):
    kind = replace(T.PINES, pressler=pressler)
    n, d, h, foot = np.array([800.0]), np.array([18.0]), np.array([16.0]), np.array([9.0])
    left, d1, h1, foot1, wood = T.grow(kind, n, d, h, foot, [.4], [800], [1.0])
    _, caught, _ = T.light(kind, n, d, h, foot1)
    assert wood == pytest.approx((caught * kind.use * kind.sun / 1000 / kind.dense * n).sum())
    ring = np.pi / 4 * ((d1 / 100)**2 - (d / 100)**2)
    if pressler:
        assert (ring * (foot1 + (h - foot1) / 2) * n).sum() == pytest.approx(wood)
    else:
        assert (.5 * np.pi / 4 * ((d1 / 100)**2 * h1 - (d / 100)**2 * h) * n).sum() == pytest.approx(wood)
    assert left == n and h1 == pytest.approx(h + .4)


def test_stems_go_thinnest_first_and_leaders_are_the_thickest():
    n = np.array([10.0, 10, 10])
    left, *_ = T.grow(T.OAKS, n, np.array([5.0, 9, 14]), np.array([8.0, 9, 10]), np.array([1.0, 1, 1]), [0.0], [15], [1.0])
    assert left == pytest.approx([0, 5, 10])
    assert T.leaders(np.array([36.0, 32, 32]), np.array([1.0, 2, 4])) == pytest.approx(3)
