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


def test_partial_gaps_and_shelter_recovery(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.gale_edge import gradual
    from experiments.gale_gaps import gaps

    profile = np.array([[.6], [.3], [.1]])
    inside, edge = gaps(profile, np.array([.1]), [0., .5, 1.])
    np.testing.assert_allclose(inside[0], .1)
    np.testing.assert_allclose(edge[0], profile.mean(axis=0))
    np.testing.assert_allclose(edge[-1], gradual(profile))
    # Half the falls open a gap. Row two sees a gap with probability .3.
    # Row three sees one with probability .5 * (.3 * .6 + .7 * .3).
    second = .3 * .6 + .7 * .3
    third = .5 * second * .6 + .3 * .7 * .3 + .7 * .85 * .1
    np.testing.assert_allclose(edge[1], (.6 + second + third) / 3)
    assert np.all(np.diff(inside[:, 0]) > 0)


def test_bound_allows_more_gaps_than_the_right_endpoint(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.gale_gaps import best, lower_bound

    pair = np.array([[[0.], [.2]], [[.4], [.6]]])
    limit = np.array([.5, .2])
    seen = np.array([.7])
    # Highest permitted predictions at the two endpoints are .2 and .28.
    # Across the interval allow .2 + .5 * (.6 - .2) = .4.
    assert lower_bound(pair, seen, limit) == pytest.approx(.3)
    assert best(pair, seen, limit)[0] == 42.
    assert best(pair, np.array([.25]))[0] == 0.


@pytest.mark.parametrize("shared", [0., .15])
@pytest.mark.parametrize("kind", ["pine", "spruce"])
def test_edge_rule_matches_integrated_file(monkeypatch, kind, shared):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from checks.c4_5b_felling import _edge_scores
    from experiments.gale_shared import profiles, recovery, shared_files
    from weald.processes import rates

    classes = [(16., 800., 21., 0.), (19., 580., 26., 0.)]
    h, n, dbh, _ = np.array(classes).T
    load = profiles(kind, classes, 26., 1.7, None, .72, kind == "pine")
    pair = shared_files(recovery(load, False), shared, order=96)
    a, b = pair[:, round(1000 * rates.EDGE_RESET)]
    expected = a + rates.EDGE_START * (b - a)
    actual = _edge_scores(h, np.sqrt(1e4 / n), dbh, 26., 26. * 1.7, kind, shared)
    np.testing.assert_allclose(actual, expected, atol=1e-9)


def test_shared_strength_preserves_marginals_without_gap_feedback(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.gale_shared import shared_files

    load = np.array([[.1], [-.2], [-.3], [-.4]])
    independent = shared_files(load, 0.)
    shared = shared_files(load, .15)
    np.testing.assert_allclose(independent[:, 0], shared[:, 0], atol=1e-12)
    assert shared[1, -1, 0] > independent[1, -1, 0]
    with pytest.raises(ValueError):
        shared_files(load, .25)
