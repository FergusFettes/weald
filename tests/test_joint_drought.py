"""Rain for the previous year must follow the same calendar as current rain."""
import numpy as np


def test_drought_boundaries(monkeypatch):
    monkeypatch.syspath_prepend("experiments")
    from joint_drought import schedule
    from kinds import stands

    from weald.ground import synthetic
    from weald.taxa.library import load

    ground = stands(load("british15"), np.ones((1, 15), bool), 3, compact=False).ground
    ground._climate = schedule(ground._climate)
    bucket = synthetic.water.forclim_bucket
    pairs = []

    def record(rain, *args, **kwargs):
        pairs.append(rain[0, 0, 0].sum(-1))
        return bucket(rain, *args, **kwargs)

    monkeypatch.setattr(synthetic.water, "forclim_bucket", record)
    ground.forcing(range(100, 104))
    np.testing.assert_allclose(np.array(pairs) / ground.precip[0, 0],
                               [[1, .25], [.25, .25], [.25, 1], [1, 1]])


def test_restore_after_failed_fork(monkeypatch):
    import pytest

    monkeypatch.syspath_prepend("experiments")
    from joint_drought import drought
    from kinds import stands

    from weald.taxa.library import load

    r = stands(load("british15"), np.ones((1, 15), bool), 3, compact=False)
    original = r.ground._climate

    def fail(*args, **kw):
        assert r.ground._climate != original
        raise RuntimeError("interrupted")

    monkeypatch.setattr(r, "run", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        drought(r, {}, 1, {})
    assert r.ground._climate == original
