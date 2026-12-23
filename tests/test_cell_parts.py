import numpy as np
import pytest

from weald.bench.common import runner
from weald.ground.parts import PartedGround
from weald.ground.synthetic import SyntheticGround

SITES = [{"t_mean": 9.0}, {"t_mean": 7.0, "precip": 1200.0}]


def test_one_part_is_the_ground_itself():
    g = SyntheticGround.sites(SITES, patches=2)
    a = runner("bins", g, seed_rain=1.0).run(range(20), seed=1)[1]
    b = runner("bins", PartedGround(g, 1), seed_rain=1.0).run(range(20), seed=1)[1]
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_parts_split_the_area_and_copy_the_rest():
    g = SyntheticGround.sites(SITES, patches=2)
    pg = PartedGround(g, 4)
    f0, f1 = g.forcing(range(0, 2)), pg.forcing(range(0, 2))
    assert len(pg.classes) == 4 * len(g.classes)
    np.testing.assert_allclose(f1["site_fraction"].sum(-1), f0["site_fraction"].sum(-1))
    np.testing.assert_array_equal(f1["tas"], f0["tas"])
    run = runner("bins", pg, seed_rain=1.0)
    st, raw, area = run.run(range(30), seed=1)
    assert np.isfinite(np.asarray(raw)).all() and float(np.asarray(st["n"]).sum()) > 0


@pytest.mark.parametrize("spread", [0.0, 0.2])
def test_spread_keeps_the_felled_share_and_widens_it_between_parts(spread):
    pg = PartedGround(SyntheticGround.sites([{}], patches=1), 32)
    out = {}
    for sp in (0.0, spread):
        run = runner("bins", pg, disturbance="storm", disturbance_interval=None, storm_spread=sp, number="expected")
        st = run.init_state(0)
        st, _ = run.plant(st, "pine", 50.0 / 32, 25.0)
        st2, felled = run.blow(st, 45.0, seed=1, year=3)
        share = np.asarray(felled).sum(-1) / np.maximum(np.asarray(st["n"]).sum((-2, -1)), 1e-9)
        out[sp] = share[np.asarray(st["n"]).sum((-2, -1)) > 0]
    if spread == 0.0:
        assert out[0.0].std() < 1e-9
    else:
        assert abs(out[spread].mean() - out[0.0].mean()) < 0.25 * out[0.0].mean() + 0.02
        assert out[spread].std() > 0.15
