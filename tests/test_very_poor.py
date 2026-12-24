import numpy as np

from weald.bench.common import SEED_RAIN, runner
from weald.core.model import RAW
from weald.ground.synthetic import SyntheticGround
from weald.taxa.library import load

LIB = load("british15").subset(["alder", "birch", "pine", "hazel"])


def _recruits(base, very_poor):
    g = SyntheticGround.sites([{"t_mean": 8.0, "precip": 1200}], patches=2)
    g.class_overrides = {"base_status": np.full((1, 2, len(g.classes)), base)}
    r = runner("bins", g, lib=LIB, number="expected", seed_rain=SEED_RAIN, very_poor=very_poor)
    _, obs, _ = r.run(range(0, 3))
    return np.asarray(obs)[..., RAW.index("recruits")].sum((0, 1, 2, 3))


def test_very_poor_entry_acts_on_peat_only():
    off, rich, peat = _recruits(0.1, "off"), _recruits(0.5, "entry"), _recruits(0.1, "entry")
    np.testing.assert_allclose(rich, off)
    np.testing.assert_allclose(peat / off, [0.0, 0.5, 1.0, 1.0])  # alder, birch, pine, hazel (unrated)


def test_poor_peat_entry_can_be_set_by_config():
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.taxa.library import load

    g = SyntheticGround.sites([{}], patches=1)
    lib = load("british15").subset(["alder", "birch", "pine"])
    p = runner("bins", g, lib=lib).model.params0["poor_peat_entry"]
    q = runner("bins", g, lib=lib, poor_peat_entry=(("birch", 1.0),)).model.params0["poor_peat_entry"]
    assert np.allclose(p, [0.0, 0.5, 1.0]) and np.allclose(q, [0.0, 1.0, 1.0])
