"""The block view of britain_square.py on a stand-in for wold's MapGround: no store needed."""
import sys
from dataclasses import make_dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from weald.run.national import Block

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments"))
from britain_square import SEED_OUTSIDE, Part  # noqa: E402

Window = make_dataclass("Window", ["ny", "nx", "y0", "x0", "land"])
CROP = np.array([10.0, 4.0])


class Map:
    pet_form, classes = "sun", (SimpleNamespace(name="water", treeless=True), SimpleNamespace(name="slope", treeless=False))

    def __init__(self):
        self.grid, self.back = Window(4, 6, 0, 0, np.ones((4, 6), bool)), np.full((4, 6, 2), np.nan)

    def forcing(self, years, part):
        share = np.stack([np.full((4, 6), 0.2), np.full((4, 6), 0.8)], -1)
        return {"site_fraction": np.stack([share[part] for _ in years]), "t_cold": np.zeros((len(years), 4, 6))[(slice(None), *part)]}

    def accept(self, year, fields, part):
        self.back[part] = fields["crown_cover"]


def views(split, **kw):
    mg, where = Map(), np.arange(24.0).reshape(4, 6)
    return mg, where, [Part(mg, Block(0, x, 4, 3), {"dams": where}, CROP, split, **kw) for x in (0, 3)]


def test_blocks_cut_the_map_and_hand_it_back_whole():
    mg, where, parts = views(1)
    dams = np.concatenate([p.forcing(range(0, 2))["dams"][0] for p in parts], -1)
    assert np.array_equal(dams, where)
    for p in parts:
        p.accept(0, {"crown_cover": np.ones((4, 3, 2)) * p.grid.x0})
    assert np.array_equal(mg.back[..., 1], np.repeat([[0.0] * 3 + [3.0] * 3], 4, 0))


def test_split_keeps_the_ground_and_means_the_crowns():
    mg, _, (p, _) = views(4)
    share = p.forcing(range(0, 1))["site_fraction"]
    assert share.shape[-1] == len(p.classes) == 8 and np.allclose(share.sum(-1), 1) and np.allclose(share[..., 4:], 0.2)
    p.accept(0, {"crown_cover": np.broadcast_to(np.arange(8.0), (4, 3, 8))})
    assert np.allclose(mg.back[0, 0], [1.5, 5.5])


def test_outside_seed_stops_and_neighbours_seed_is_told_apart():
    _, _, (p, _) = views(1, seed_years=1)
    p.seed_near = np.full((4, 3, 2), 2.0)
    f = p.forcing(range(0, 2))
    assert np.allclose(f["seed_in"][0, 0, 0], SEED_OUTSIDE * CROP) and not f["seed_in"][1].any()
    assert np.all(f["seed_near"] == 2.0)
