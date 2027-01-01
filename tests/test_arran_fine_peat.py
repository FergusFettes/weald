"""Arran's fine ground in blocks (experiments/arran_fine_peat.py), on stand-ins: no store, no wold."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments"))
import arran_fine_peat as A  # noqa: E402

from weald.run.national import pack  # noqa: E402


class Fine:
    """Counts how often it is worked, and wants whole crowns as FineGround does."""

    def __init__(self):
        self.grid, self.worked, self.took = SimpleNamespace(shape=(2, 4)), [], {}

    def forcing(self, years):
        self.worked.append(years.start)
        return {"x": np.broadcast_to(np.arange(8.0).reshape(2, 4), (len(years), 2, 4))}

    def accept(self, year, fields):
        assert np.isfinite(fields["crown_cover"]).all()
        self.took[year] = fields["crown_cover"]


def test_a_period_is_worked_once_and_the_crowns_go_back_whole():
    fine = Fine()
    g, parts = A.Shared(fine), [(slice(0, 2), slice(0, 2)), (slice(0, 2), slice(2, 4))]
    for start in (0, 5):
        cut = [g.forcing(range(start, start + 5), p)["x"] for p in parts]
        assert np.array_equal(np.concatenate(cut, -1)[0], np.arange(8.0).reshape(2, 4))
        for i, p in enumerate(parts):
            g.accept(start + 4, {"crown_cover": np.full((2, 2, 3), float(i))}, p)
    assert fine.worked == [0, 5]
    assert list(fine.took) == [4] and fine.took[4][0, :, 0].tolist() == [0, 0, 1, 1]


def test_borders_on_kilometre_lines():
    land = np.ones((30, 30), bool)
    squares = (np.arange(30)[:, None] // 10 + np.arange(30) // 10) % 2 == 1
    assert A.borders(squares, land) == (120, 1.0)
    assert A.borders(np.roll(squares, 3, (0, 1)), land)[1] == 0
    assert A.borders(squares, np.zeros_like(land)) == (0, 0.0)


def test_the_jump_across_kilometre_lines():
    land, ramp = np.ones((30, 30), bool), np.add(*np.indices((30, 30))).astype(float)
    assert A.jump(ramp, land) == 1
    assert A.jump(ramp + 9 * (np.arange(30) // 10), land) == pytest.approx(5.5)


def seed_file(path, **change):
    got = {"bp": np.array([300, 200, 100, 0]), "taxa": ["pine", "birch"], "cell_m": 100.0, "seed": np.zeros((4, 340, 220, 2), "f4"), "far": np.zeros((4, 340, 220, 2), "f4")} | change
    got["seed"][:, 300, 105, 1] = [1, 2, 3, 4]
    np.savez(path, **got)
    return path


def test_mainland_seed_by_century_kind_and_cell(tmp_path):
    p, box = seed_file(tmp_path / "s.npz"), (195_000, 623_000, 200_000, 628_000)
    m = A.Mainland(p, ["birch", "oak", "pine"], (195_000, 619_000, 200_000, 624_000), start=250)
    assert [float(m.near[m.at(y), 10, 5, 0]) for y in (0, 49, 50, 150, 250)] == [1, 1, 2, 3, 4]
    assert m.there().tolist() == [True, False, False]
    with pytest.raises(ValueError, match="has not"):
        A.Mainland(p, ["birch"], box, start=250)
    with pytest.raises(ValueError, match="no mainland seed"):
        A.Mainland(p, ["birch", "pine"], box, start=500).at(0)


def test_places_taken_are_the_same_packed_and_not():
    n = np.zeros((2, 2, 2, 6), "f4")
    n[0, 1, 1, [0, 4]], n[1, 0, 0, 2] = 1, 1
    st = {"frac": (n > 0).any(-1).astype("f4"), "n": n}
    got = A.taken(st)
    assert got[:, 0, 1, 1].tolist() == [2, 5] and got[:, 1, 0, 0].tolist() == [1, 3] and got.sum() == 11
    assert np.array_equal(got, A.taken(pack(st)))
