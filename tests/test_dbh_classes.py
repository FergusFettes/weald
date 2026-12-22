import numpy as np
import pytest

from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates

DIAM = dict(growth_state="diameter", allometry="light", bin_axis="dbh", bin_flux="face", number="expected",
            disturbance_interval=None, est_cap=0.0, seed_rain=0.0, mortality=())


def _cohort(rep, years, **kw):
    run = runner(rep, SyntheticGround.sites([{}], patches=1), **kw)
    st = run.init_state(0)
    frac = np.asarray(st["frac"]).reshape(-1)
    stems = np.zeros(frac.size); stems[int(frac.argmax())] = 2
    st, _ = run.plant(st, "pine", stems.reshape((1, 1, -1)), rates.H0, dbh=rates.D_REC)
    st, _, _ = run.run(range(years), seed=1, state=st)
    m = run.model
    h, n, pe, _ = m._elements(st, m.live(run.params))
    d = np.asarray(rates.stem_dbh(h, pe))
    return st, np.asarray(h), np.asarray(n), d, run


def test_bins_refuse_diameter_growth_on_height_classes():
    with pytest.raises(ValueError, match="diameter classes"):
        runner("bins", SyntheticGround.sites([{}], patches=1), growth_state="diameter", bin_axis="height")


def test_diameter_classes_keep_stems_and_heights_in_range():
    st, h, n, _, run = _cohort("bins", 30, **DIAM)
    assert n.sum() == pytest.approx(2.0, rel=1e-12)
    hm = float(np.asarray(run.params["h_max"]).ravel()[run.lib.names.index("pine")])
    live = h[n > 0]
    assert (live >= rates.H0).all() and (live <= hm).all()


def test_diameter_classes_follow_individuals():
    *_, n_i, d_i, _ = _cohort("individuals", 40, **{k: v for k, v in DIAM.items()
                                                     if k not in ("bin_axis", "bin_flux", "number")})
    _, _, n_b, d_b, _ = _cohort("bins", 40, n_bins=80, **DIAM)
    mi, mb = (d_i * n_i).sum() / n_i.sum(), (d_b * n_b).sum() / n_b.sum()
    assert mb == pytest.approx(mi, rel=0.03)
