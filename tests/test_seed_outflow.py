"""Seeds a block sends out are the model's own seed production: mature crowns only, none where seed does not set."""

from types import SimpleNamespace

import numpy as np

from weald.bench.common import runner
from weald.core.model import RAW
from weald.ground.synthetic import SyntheticGround
from weald.run.national import National


def test_outflow_is_the_models_seed_production():
    raw = np.zeros((1, 1, 1, 2, len(RAW)))
    raw[..., RAW.index("ca")] = 500.0  # crowns standing, the tallest ripe
    raw[..., RAW.index("hmax")] = 20.0
    raw[..., 0, 1, RAW.index("seeds")] = 7.0  # taxon 0 sets no seed, taxon 1 seven
    me = SimpleNamespace(seed_m2=np.array([1.0, 1.0]), h_mat=np.array([5.0, 5.0]))
    assert np.allclose(National._seeds_out(me, None, raw), [[[0.0, 7.0]]])


def test_seed_column_counts_ripe_crowns_where_seed_sets():
    g = SyntheticGround.sites([{}], patches=2)
    run = runner("bins", g, seed_rain=1.0)
    _, raw, _ = run.run(range(40))
    seeds, ca = raw[..., RAW.index("seeds")], raw[..., RAW.index("ca")]
    m = run.model
    assert (seeds >= 0).all() and seeds[-1].sum() > 0
    cap = np.asarray(m.params0["seed_m2"]) * ca[:-1]  # seed is set by the year's opening stand, last year's close
    assert (seeds[1:] <= cap * (1 + 1e-9) + 1e-9).all()
    assert seeds[1:].sum() < cap.sum()  # unripe crowns set none
