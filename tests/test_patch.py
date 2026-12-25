import numpy as np
import pytest

from weald.bench.common import runner
from weald.core.model import RAW
from weald.ground.synthetic import SyntheticGround
from weald.taxa.library import load

KINDS = ["birch", "pine", "oak", "beech"]


def _wood(side, years, n_sites=4, **kw):
    g0 = SyntheticGround.sites([{}] * n_sites, patches=1, cell_m=side)

    class G:
        grid, classes, static = g0.grid, g0.classes, staticmethod(g0.static)

        def accept(self, *a):
            pass

        def forcing(self, yy):
            return g0.forcing(yy) | {"seed_in": np.full((len(yy), *g0.grid.shape, len(KINDS)), 5.0)}

    r = runner("individuals", G(), lib=load("british15").subset(KINDS), dtype="float32", seed_rain=0.0, disturbance_interval=None,
               growth_budget="light", est_light="score", establishment="counted_seed", vigour_sd=0.1,
               mortality=("background_max_age", "slow_growth_forclim", "growth_table", "cold_dieback", "flood_stress"), **kw)
    r.params = dict(r.params) | {"seed_m2": r.params["seed_m2"] * 0}
    st, raw, area = r.run(range(years), seed=1)
    ha = float(np.asarray(area[-1]).sum()) / 1e4
    q = lambda k: float(np.asarray(raw[-1][..., RAW.index(k)]).sum()) / ha  # noqa: E731
    return st, q("stems"), q("ba"), r


def test_single_trees_refuse_a_stand_their_slots_cannot_fill():
    with pytest.raises(ValueError, match="patch_m2"):
        _wood(500.0, 1)


def test_a_patch_speaks_for_a_national_stand_as_a_small_stand_does():
    _, s30, b30, _ = _wood(30.0, 40, n_sites=8)
    _, s500, b500, _ = _wood(500.0, 40, n_sites=8, patch_m2=900.0)
    assert 0.75 < s500 / s30 < 1.33 and 0.75 < b500 / b30 < 1.33


def test_planted_trees_draw_their_vigour():
    st, *_, r = _wood(30.0, 1, n_sites=8)
    m = r.model
    st = st | {k: np.zeros_like(st[k]) for k in ("n", "h", "vig")}
    new, _ = m.plant(st, 0, np.full(st["n"].shape[:-1], 200.0), 1.3)
    v = np.asarray(new["vig"])[np.asarray(new["n"]) > 0]
    assert v.size > 100 and 0.8 < v.std() < 1.2 and abs(v.mean()) < 0.2
