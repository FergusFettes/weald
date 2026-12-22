"""Bins' recruits grow from the height individuals' recruits enter at."""

import numpy as np
import pytest

from weald.bench.common import preset, runner
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates


def test_bin_zero_is_centred_on_recruit_height():
    r = runner("bins", SyntheticGround.sites([{}], patches=1), **preset("bins", "weald-height"))
    assert float(r.model.h_bins[0]) == pytest.approx(rates.H0)
    assert float(r.model.h_bins[-1]) + r.model.dh / 2 == pytest.approx(r.model.cfg.h_top)


def test_a_recruit_cohort_grows_alike_in_both():
    g = SyntheticGround.sites([dict(t_mean=10.5, precip=850, soil_depth=1.2)], patches=8)
    kw = dict(seed_rain=0.0, disturbance_interval=None, mortality=(), est_cap=0.0)
    mean_h = {}
    for rep in ("bins", "individuals"):
        r = runner(rep, g, number="expected" if rep == "bins" else "whole", **(preset(rep, "weald-height") | kw))
        s = r.plant(r.init_state(0), "oak", 3.0, height=rates.H0)[0]
        s = r.run(range(30), state=s, seed=1)[0]
        n = np.asarray(s["n"])
        h = np.broadcast_to(np.asarray(r.model.h_bins), n.shape) if rep == "bins" else np.asarray(s["h"])
        mean_h[rep] = float((n * h).sum() / n.sum())
    assert mean_h["bins"] == pytest.approx(mean_h["individuals"], rel=0.05)


@pytest.mark.parametrize("n_bins", [20, 25, 40, 80, 120])
def test_bin_zero_is_exact(n_bins):
    r = runner("bins", SyntheticGround.sites([{}], patches=1), n_bins=n_bins, **preset("bins", "weald-height"))
    assert float(r.model.h_bins[0]) == rates.H0


def test_resume_under_another_layout_is_refused(tmp_path):
    g = SyntheticGround.sites([{}], patches=2)
    a, b = runner("bins", g, **preset("bins", "weald-height")), runner("bins", g, n_bins=80, **preset("bins", "weald-height"))
    a.run(range(10), seed=1, checkpoint=tmp_path)
    st = a.load(tmp_path / "state_10.npz")
    assert set(st) == set(a.init_state(0))
    with pytest.raises(ValueError, match="bin layout"):
        b.load(tmp_path / "state_10.npz")
