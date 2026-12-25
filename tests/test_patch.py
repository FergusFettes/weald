import numpy as np
import pytest

from weald.bench.common import runner
from weald.core.model import RAW
from weald.ground.synthetic import SyntheticGround
from weald.taxa.library import load

KINDS = ["birch", "pine", "oak", "beech"]


def _wood(side, years, n_sites=4, own_seed=False, **kw):
    g0 = SyntheticGround.sites([{}] * n_sites, patches=1, cell_m=side)

    class G:
        grid, classes, static = g0.grid, g0.classes, staticmethod(g0.static)

        def accept(self, *a):
            pass

        def forcing(self, yy):
            return g0.forcing(yy) | {"seed_in": np.full((len(yy), *g0.grid.shape, len(KINDS)), 5.0)}

    r = runner("individuals", G(), lib=load("british15").subset(KINDS), dtype="float32", seed_rain=0.0, disturbance_interval=None,
               growth_budget="light", light_even=True, est_light="score", establishment="counted_seed", vigour_sd=0.1,
               mortality=("background_max_age", "slow_growth_forclim", "growth_table", "cold_dieback", "flood_stress"), **kw)
    if not own_seed:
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


def test_founders_on_patches_keep_their_mean():
    from weald.run.national import National
    _, _, _, r = _wood(60.0, 1, n_sites=400, patch_m2=900.0)
    st = r.init_state()
    st = st | {"n": np.zeros_like(st["n"])}
    fm = np.zeros(st["n"].shape[:-2] + (len(KINDS),), np.int64)
    fm[..., KINDS.index("oak")] = 1
    st = National._found(r, st, fm, np.random.default_rng(1), year=3, seed=1)
    told = float((np.asarray(st["n"]) * np.asarray(r.model.speaks(st["frac"]))[..., None]).sum())
    assert 0.75 < told / fm.sum() < 1.33


def test_rooks_get_the_seed_the_patch_speaks_for():
    import jax
    import weald.core.model as M
    seen = {"rook": [], "dens": []}
    orig_r, orig_s = M.Model.rook_density, M.Model.seed_density

    def keep(k):
        return lambda v: seen[k].append(float(v))

    def rook(self, seeds_t):
        jax.debug.callback(keep("rook"), seeds_t.sum())
        return orig_r(self, seeds_t)

    def dens(self, seeds_t, area, tiled=None):
        jax.debug.callback(keep("dens"), seeds_t.sum())
        return orig_s(self, seeds_t, area, tiled)

    M.Model.rook_density, M.Model.seed_density = rook, dens
    try:
        if True:
            _wood(500.0, 60, n_sites=4, own_seed=True, patch_m2=900.0, dispersal="two_dt", support_m=5000.0, bird_carry="high", compact=False)
    finally:
        M.Model.rook_density, M.Model.seed_density = orig_r, orig_s
    r, d = np.array(seen["rook"]), np.array(seen["dens"])
    assert len(r) == len(d) and d.max() > 0 and np.allclose(r, d, rtol=1e-6)


def test_planted_vigour_is_drawn_anew_by_year():
    st, *_, r = _wood(30.0, 1, n_sites=8)
    st = st | {k: np.zeros_like(st[k]) for k in ("n", "h", "vig")}
    one = np.full(st["n"].shape[:-1], 50.0)
    a, _ = r.model.plant(st, 0, one, 1.3, gcell=r.gcell, seed=1, year=10)
    b, _ = r.model.plant(st, 0, one, 1.3, gcell=r.gcell, seed=1, year=11)
    assert not np.allclose(np.asarray(a["vig"]), np.asarray(b["vig"]))


def test_single_trees_take_ground_that_rises_from_nothing_but_refuse_a_gain():
    from weald.ground.contract import SITE_CLASSES

    def ground(grow):
        def schedule(y):
            f = np.zeros((4, 4, len(SITE_CLASSES)))
            new = 0.0 if y < 5 else (0.2 if not grow or y < 8 else 0.3)
            f[..., 0], f[..., 1] = 0.5, 0.5 - new
            f[..., 2] = new
            return f
        g = SyntheticGround.landform("flat", n=4, fraction_schedule=schedule)
        g.fraction_schedule = schedule
        return g

    runner("individuals", ground(False), seed_rain=1.0, observe="domain").run(range(12), seed=1)
    with pytest.raises(ValueError, match="changes class"):
        runner("individuals", ground(True), seed_rain=1.0, observe="domain").run(range(12), seed=1)
