"""Bins' recruits grow from the height individuals' recruits enter at."""

import numpy as np
import pytest

from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates


def test_bin_zero_is_centred_on_recruit_height():
    r = runner("bins", SyntheticGround.sites([{}], patches=1))
    assert float(r.model.h_bins[0]) == pytest.approx(rates.H0)
    assert float(r.model.h_bins[-1]) + r.model.dh / 2 == pytest.approx(r.model.cfg.h_top)


def test_a_recruit_cohort_grows_alike_in_both():
    g = SyntheticGround.sites([dict(t_mean=10.5, precip=850, soil_depth=1.2)], patches=8)
    kw = dict(seed_rain=0.0, disturbance_interval=None, mortality=(), est_cap=0.0)
    mean_h = {}
    for rep in ("bins", "individuals"):
        r = runner(rep, g, number="expected" if rep == "bins" else "whole", **kw)
        s = r.plant(r.init_state(0), "oak", 3.0, height=rates.H0)[0]
        s = r.run(range(30), state=s, seed=1)[0]
        n = np.asarray(s["n"])
        h = np.broadcast_to(np.asarray(r.model.h_bins), n.shape) if rep == "bins" else np.asarray(s["h"])
        mean_h[rep] = float((n * h).sum() / n.sum())
    assert mean_h["bins"] == pytest.approx(mean_h["individuals"], rel=0.05)
