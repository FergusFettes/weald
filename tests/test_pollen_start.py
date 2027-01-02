"""The start of experiments/pollen_start.py: shares of crown, and one wood made of many."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments"))
import pollen_start as ps  # noqa: E402


def test_kept_trees_give_the_shares_asked_for():
    share, cover = np.array([[0.5, 0.3, 0.2, 0.0]]), np.array([[0.4, 0.9, 0.8, 0.0]])
    p = ps.kept_chance(share, cover)
    assert np.isclose(p.sum(), 1)
    crown = p * cover
    assert np.allclose(crown / crown.sum(), share)


def test_alder_and_willow_stand_on_wet_ground_alone_and_no_kind_where_it_cannot_live():
    lives = np.ones((3, len(ps.KINDS)), bool)
    lives[2, ps.KINDS.index("hazel")] = False
    s = ps.start_shares("middle", ["floodplain", "mid_slope", "mid_slope"], lives)
    swamp = [k in ps.SWAMP for k in ps.KINDS]
    assert np.allclose(s.sum(1), 1)
    assert np.allclose(s[:, swamp].sum(1), [ps.WET_SHARE, 0, 0])
    assert s[2, ps.KINDS.index("hazel")] == 0


def test_a_tree_keeps_all_its_fields_and_empty_places_come_last():
    rng = np.random.default_rng(0)
    woods = []
    for t in range(2):
        n = (rng.random((40, 50)) < 0.6).astype("f4")
        woods.append({"n": n, "tx": np.where(n > 0, t, 0), "h": np.where(n > 0, 10.0 * (t + 1) + rng.random(n.shape), 0), "frac": np.ones(40), "sdl": np.full((40, 2, 3), t + 1.0)})
    got = ps.compose(woods, np.tile([0.25, 0.75], (40, 1)), rng)
    on = got["n"] > 0
    assert np.array_equal(np.floor(got["h"][on] / 10) - 1, got["tx"][on])
    assert not (on[:, 1:] & ~on[:, :-1]).any() and not got["h"][~on].any()
    assert np.allclose([(on & (got["tx"] == t)).sum() / (woods[t]["n"] > 0).sum() for t in (0, 1)], [0.25, 0.75], atol=0.05)
    assert np.allclose(got["sdl"], 0.25 * 1 + 0.75 * 2)


def test_the_book_closes():
    from types import SimpleNamespace

    from weald.processes import rates

    r = SimpleNamespace(model=SimpleNamespace(params0={"h_max": np.array([30.0, 40.0])}), lib=SimpleNamespace(names=["a", "b"]))
    b = ps.Book(r, np.array([2.0]))
    st = lambda n, tx, d0: {"n": np.array([n], "f4"), "tx": np.array([tx]), "h": np.array([[9.0] * len(n)]), "d0": np.array([d0], float)}  # noqa: E731
    b.add(st([1, 1, 0, 1], [0, 1, 0, 0], [0, 0, 0, 5]))
    before = b.told()["size"].sum(0)
    b.add(st([1, 1, 1, 1], [0, 0, 1, 0], [1, 0, 0, 0]))  # grew; died and another kind took its place; came; died and its own kind came in smaller
    t = b.told()
    assert np.allclose(t["size"].sum(0), before + t["grown"] - t["died"] + t["came"])
    assert t["dead_trees"].tolist() == [2, 2] and t["new_trees"].tolist() == [4, 2]
    d = float(rates.dbh(np.array(9.0), 30.0)) + 1
    assert np.isclose(t["start_left"][0], 2 * np.pi * d**2 / 4e4) and t["start_left"][1] == 0
