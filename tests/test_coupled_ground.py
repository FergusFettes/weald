"""A ground whose years follow each other and which reads the crowns handed back, as wold's MapGround does."""
import numpy as np
import pytest

from weald.bench.common import runner
from weald.ground.parts import PartedGround
from weald.ground.patched import Patched
from weald.ground.synthetic import SyntheticGround


class InOrder:
    """Years once each, in order, never back; crown cover by stand or not at all."""
    yearly = True

    def __init__(self, last=None, **weather):
        self.g = SyntheticGround.landform("flat", n=4, cell_m=250.0, **weather)
        self.grid, self.classes, self.static = self.g.grid, self.g.classes, self.g.static
        self.last, self.crowns = last, {}

    def forcing(self, years):
        if self.last is not None and not self.last <= years.start <= self.last + 1:
            raise ValueError(f"year {years.start} asked for after {self.last}")
        self.last = years[-1]
        return self.g.forcing(years)

    def accept(self, year, fields):
        v = np.asarray(fields["crown_cover"])
        assert v.shape == (*self.grid.shape, len(self.classes))
        self.crowns[year] = v


OAK = dict(seed_rain=1.0, chunk=1, oak_measured=True)  # changes traits, so the first run traces the step


def test_a_run_taken_up_on_ground_that_cannot_go_back():
    whole = InOrder()
    want = runner("bins", whole, **OAK).run(range(8), seed=1)[1]
    st = runner("bins", InOrder(), **OAK).run(range(5), seed=1)[0]
    on = InOrder(last=4)
    got = runner("bins", on, year0=5, **OAK).run(range(5, 8), seed=1, state=st)[1]
    np.testing.assert_array_equal(got, want[5:])
    assert sorted(on.crowns) == [5, 6, 7]


def test_a_run_begun_late_on_ground_that_cannot_go_back():
    runner("bins", InOrder(last=4), year0=5, **OAK).run(range(5, 6), seed=1)
    run = runner("bins", InOrder(last=4), year0=5, seed_rain=1.0, chunk=1)
    with pytest.raises(ValueError, match="nothing in this config reads"):  # the guard still holds there
        run.run(range(5, 6), params=run.params | {"lc": run.params["lc"] * 1.1})


def test_the_check_of_edits_leaves_the_running_means_alone(tmp_path):
    kw = OAK | dict(climate="yearly", disturbance="none")
    weather = dict(t_sea=4.0, t_sd=2.0, p_cv=0.2, seed=42)
    want = runner("bins", InOrder(**weather), **kw).run(range(20), seed=1)[1]
    first = runner("bins", InOrder(**weather), **kw)
    first.save(first.run(range(10), seed=1)[0], tmp_path / "cut.npz")
    second = runner("bins", InOrder(last=9, **weather), year0=10, **kw)
    st = second.load(tmp_path / "cut.npz")
    got = second.run(range(10, 20), seed=1, state=st)[1]
    assert sorted(second.hist()["t_cold"]) == list(range(20))
    np.testing.assert_array_equal(got, want[10:])


def test_tiles_hand_back_the_same_crowns_as_none():
    a, b = InOrder(), InOrder()
    a.g.site_fraction = b.g.site_fraction = np.random.default_rng(0).dirichlet(np.ones(len(a.classes)), a.grid.shape)  # cells differ, so a wrong order shows
    kw = dict(seed_rain=1.0, chunk=1, number="expected")
    runner("bins", a, **kw).run(range(12), seed=1)
    runner("bins", b, tiles=(2, 2), **kw).run(range(12), seed=1)
    assert np.ptp(a.crowns[11], axis=(0, 1)).max() > 1e-3
    np.testing.assert_allclose(b.crowns[11], a.crowns[11], rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("observe", ["row", "domain"])
def test_sums_over_stands_are_refused_where_the_ground_reads_crowns(observe):
    for g in (InOrder(), PartedGround(InOrder(), 2), Patched(InOrder(), 2)):
        with pytest.raises(ValueError, match='observe="stand"'):
            runner("bins", g, chunk=1, observe=observe)
    slow = InOrder()
    slow.yearly, slow.block = False, 10  # meets the trees every ten years
    for g in (slow, PartedGround(slow, 2)):
        with pytest.raises(ValueError, match='observe="stand"'):
            runner("bins", g, observe=observe)


@pytest.mark.parametrize("split", [Patched, PartedGround])
def test_parts_of_a_stand_hand_back_their_mean(split):
    g = InOrder()
    run = runner("bins", split(g, 2), seed_rain=1.0, chunk=1)
    _, raw, area = run.run(range(12), seed=1)
    cc = np.asarray(run.export(raw[-1], area[-1])["crown_cover"])
    assert cc.shape[-1] == 2 * len(g.classes) and cc.max() > 0 and not np.allclose(cc[..., 0::2], cc[..., 1::2])
    np.testing.assert_allclose(g.crowns[11], (cc[..., 0::2] + cc[..., 1::2]) / 2, rtol=1e-6)
