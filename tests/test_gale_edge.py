"""Synthetic files of trees in a gale."""

from pathlib import Path

import numpy as np
import pytest


def test_edge_multiplier_uses_peak_on_both_sides(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.gale_edge import exposure

    x = np.array([0.15, 0.25])
    np.testing.assert_allclose(exposure(x, 5), 1)
    assert np.all(exposure(x, 0) > exposure(x, 1))
    assert np.all(exposure(x, 1) > 1)


def test_advance_conditions_on_the_previous_tree_only(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.gale_edge import advance

    inside = np.array([0.0, 0.2, 0.5])
    edge = np.array([1.0, 0.6, 0.5])
    # In the middle file row two falls with probability .6² + .4 × .2.
    np.testing.assert_allclose(advance(inside, edge, 2), [1, 0.52, 0.5])
    np.testing.assert_allclose(advance(inside, edge, 1), edge)
    assert np.all(advance(inside, edge, 10) <= advance(inside, edge, 2))
    with pytest.raises(ValueError):
        advance(inside, edge, 0)


def test_gradual_matches_advance_when_shelter_is_immediate(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.gale_edge import advance, gradual

    profile = np.array([[0.6, 0.9]] + [[0.2, 0.1]] * 9)
    np.testing.assert_allclose(gradual(profile), advance(profile[1], profile[0], 10))


def test_gradual_recovery_after_two_survivors(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.gale_edge import gradual

    # Row two falls with probability .6² + .4 × .3. Before row three,
    # probabilities of zero, one and two standing predecessors are .48, .24, .28.
    third = .48 * .6 + .24 * .3 + .28 * .1
    np.testing.assert_allclose(gradual(np.array([[.6], [.3], [.1]])), (.6 + .48 + third) / 3)


def test_first_damage_changes_pine_alone_at_matched_cap(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.gale_edge import probabilities

    stands = [(18., 625., 25., 0.)]
    for kind in ("pine", "spruce"):
        full = probabilities(kind, stands, 26., matched_cap=True)
        damaged = probabilities(kind, stands, 26., matched_cap=True, pine_hold=.72)
        for before, after in zip(full[1:], damaged[1:], strict=True):
            if kind == "pine":
                assert np.all(after > before)
            else:
                np.testing.assert_array_equal(before, after)
