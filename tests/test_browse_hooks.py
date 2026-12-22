"""Hooks for browsers: clear within reach, establishment scaled from outside, what is below a height."""

import numpy as np
import pytest

from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround


def stems(st):
    return float(np.asarray(st["n"]).sum())


class Scaled:
    """A ground adding est_scale (ny, nx, C, T) to the inner forcing."""

    def __init__(self, inner, scale):
        self.inner, self.grid, self.classes, self.scale = inner, inner.grid, inner.classes, scale

    def static(self):
        return self.inner.static()

    def forcing(self, years):
        f = self.inner.forcing(years)
        return f | {"est_scale": np.broadcast_to(self.scale, (len(years),) + self.scale.shape).copy()}

    def accept(self, year, fields):
        pass


@pytest.mark.parametrize("rep", ["bins", "individuals"])
def test_clear_within_reach(rep):
    run = runner(rep, SyntheticGround.sites([{}], patches=2), seed_rain=1.0)
    st, _, _ = run.run(range(10), seed=1)
    lo, hi = 0.0, 3.0
    st2, removed = run.clear(st, 1.0, heights=(lo, hi), seed=5)
    assert removed.sum() > 0 and stems(st2) == pytest.approx(stems(st) - removed.sum(), abs=1e-6)
    tall_before = run.below(st, 1e9)["stems"].sum() - run.below(st, hi)["stems"].sum()
    tall_after = run.below(st2, 1e9)["stems"].sum() - run.below(st2, hi)["stems"].sum()
    assert tall_after == pytest.approx(tall_before)
    a, ra = run.clear(st, 0.5, seed=5)
    b, rb = run.clear(st, 0.5, seed=5, heights=(-1.0, np.inf))
    assert np.array_equal(ra, rb) and np.array_equal(np.asarray(a["n"]), np.asarray(b["n"]))


def test_below_everything_is_all_stems():
    run = runner("bins", SyntheticGround.sites([{}], patches=2), seed_rain=1.0)
    st, _, _ = run.run(range(60), seed=1)
    b = run.below(st, np.inf)
    assert b["stems"].sum() == pytest.approx(stems(st))
    assert (b["leaf_area"] >= b["crown_cover"]).all() and run.below(st, 0.0)["stems"].sum() == 0


@pytest.mark.parametrize("compact", [False, True])
def test_est_scale(compact):
    g = SyntheticGround.landform("catena", n=8)
    C, T = len(g.classes), 15
    one = Scaled(g, np.ones(g.grid.shape + (C, T)))
    a = runner("bins", g, seed_rain=1.0, compact=compact).run(range(30), seed=2)[1]
    b = runner("bins", one, seed_rain=1.0, compact=compact).run(range(30), seed=2)[1]
    assert np.array_equal(a, b)
    run = runner("bins", g, seed_rain=1.0)
    s = np.ones(g.grid.shape + (C, T))
    s[..., run.lib.names.index("birch")] = 0.0
    c = runner("bins", Scaled(g, s), seed_rain=1.0, compact=compact).run(range(30), seed=2)[1]
    i = run.lib.names.index("birch")
    assert a[..., i, 0].sum() > 0 and c[..., i, 0].sum() == 0
