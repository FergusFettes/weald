import numpy as np

from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround
from weald.taxa.library import load


def _params(**kw):
    g = SyntheticGround.sites([{"t_mean": 9.5, "precip": 800}], patches=2)
    r = runner("bins", g, lib=load("british15").subset(["hazel", "oak", "pine"]), resprout="stump", growth_state="diameter", **kw)
    return {k: np.asarray(r.model.params0[k]) for k in ("sprout_p", "sprout_d0", "sprout_d1")}


def test_sprouts_wait_for_the_youngest_age_and_only_listed_taxa_sprout():
    age, rec = _params(), _params(sprout_from="recruit")
    assert (age["sprout_d0"][:2] > rec["sprout_d0"][:2]).all()
    hazel = _params(sprout_taxa=("hazel",))
    np.testing.assert_allclose(hazel["sprout_p"], [0.95, 0.0, 0.0])
