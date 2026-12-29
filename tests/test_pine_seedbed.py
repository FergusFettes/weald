import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest

from weald.bench import common
from weald.ground.synthetic import pine_seedbed

BENCH = Path(__file__).parents[1] / "bench_box" / "mar_lodge.py"


def test_only_short_and_dry_gain_entry():
    short = np.array([[True, True], [False, False]])
    scale = pine_seedbed(short, short.T, mean=4, background=.25)
    np.testing.assert_array_equal(scale, [[15.25, .25], [.25, .25]])
    assert scale.mean() == 4
    with pytest.raises(ValueError, match="no suitable"):
        pine_seedbed(short, ~short, mean=1, background=.25)
    np.testing.assert_array_equal(pine_seedbed(short, ~short, mean=1, background=1), np.ones_like(scale))


def test_refuse_missing_or_inconsistent_maps():
    dry = np.array([True, False])
    for short in (None, [True], [1., np.nan]):
        with pytest.raises(ValueError, match="boolean"):
            pine_seedbed(short, dry, mean=1, background=.25)
    with pytest.raises(ValueError, match="background"):
        pine_seedbed(dry, dry, mean=1, background=2)


def _setup_bench(monkeypatch, tmp_path, *, bed=None, mean=None, side=8):
    gusts = tmp_path / "calm.npz"
    np.savez(gusts, g50_9=30., gust_9_1=np.zeros(30))
    monkeypatch.setenv("GUSTS", str(gusts))
    monkeypatch.delenv("BITES", raising=False)
    monkeypatch.setenv("SIDE", str(side))
    if bed is None:
        monkeypatch.delenv("BED", raising=False)
        monkeypatch.delenv("MEAN", raising=False)
    else:
        monkeypatch.setenv("BED", bed)
        monkeypatch.setenv("MEAN", str(mean))
    monkeypatch.setattr(sys, "argv", [str(BENCH), "lui", "high", "1"])


@pytest.mark.parametrize(("bed", "mean"), [(None, None), ("uniform", 1), ("quarter", 4), ("rare", 0.25)])
def test_mar_seedbed_wiring(monkeypatch, tmp_path, bed, mean):
    side = 8
    _setup_bench(monkeypatch, tmp_path, bed=bed, mean=mean, side=side)

    class Ready(Exception):
        pass

    def inspect(recipe, ground, **cfg):
        f = ground.forcing(range(4, 7))
        if bed is None:
            assert "est_scale" not in f
        else:
            dry, short = np.random.default_rng([1, 1]).random((2, side, side))
            expected = pine_seedbed(
                short < {"uniform": 1., "quarter": .5, "rare": .125}[bed],
                dry < (.5 if bed != "uniform" else 1.),
                mean=mean,
                background=.25,
            )
            np.testing.assert_array_equal(f["est_scale"], np.broadcast_to(expected[..., None, None], (3, side, side, 1, 1)))
            assert f["est_scale"].mean() == pytest.approx(mean)
        raise Ready

    monkeypatch.setattr(common, "make", inspect)
    with pytest.raises(Ready):
        runpy.run_path(str(BENCH))


def test_mar_seedbed_refuses_excess_entry(monkeypatch, tmp_path):
    _setup_bench(monkeypatch, tmp_path, bed="rare", mean=1000, side=8)
    with pytest.raises(ValueError, match="more young than seeds"):
        runpy.run_path(str(BENCH))


def test_mar_seedbed_good_share_uses_mask(monkeypatch, tmp_path, capsys):
    side = 8
    _setup_bench(monkeypatch, tmp_path, bed="quarter", mean=0.25, side=side)
    dry, short = np.random.default_rng([1, 1]).random((2, side, side))
    expected_good = (short < .5) & (dry < .5)
    assert expected_good.any()

    class StubModel:
        live = staticmethod(lambda params: params)
        speaks = staticmethod(lambda frac: frac)

        @staticmethod
        def _elements(st, p):
            zeros = np.zeros((side, side, 1, 1))
            return zeros, zeros, {"h_max": np.full((side, side, 1, 1), 30.0)}, None

    class StubRunner:
        model = StubModel()
        params = {}
        init_state = staticmethod(lambda year: {"frac": np.ones((side, side, 1)), "sdl": np.zeros((side, side, 1, 1, 1))})
        plant = staticmethod(lambda st, *a, **kw: (st, None))
        run = staticmethod(lambda years, state, seed: (state, None, None))

    monkeypatch.setattr(common, "make", lambda *a, **kw: StubRunner())
    runpy.run_path(str(BENCH))
    out = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert out["good_share"] == pytest.approx(float(expected_good.mean()))
    assert out["good_share"] > 0
    assert out["mean_scale"] == 0.25
    assert out["peak_scale"] == 0.25


@pytest.mark.parametrize("shadow", ["0", "-1", "nan", "inf"])
def test_invalid_shadow(monkeypatch, tmp_path, shadow):
    _setup_bench(monkeypatch, tmp_path)
    monkeypatch.setenv("SHADOW_M", shadow)
    with pytest.raises(ValueError, match="SHADOW_M"):
        runpy.run_path(str(BENCH))


def test_short_shadow_changes_pine_scale_only(monkeypatch, tmp_path):
    _setup_bench(monkeypatch, tmp_path)
    monkeypatch.setenv("SHADOW_M", "16")
    original = common.taxa(["pine"]).taxa["pine"]
    make = common.make

    class Ready(Exception):
        pass

    def inspect(recipe, ground, lib, **cfg):
        short = make(recipe, ground, lib=lib, **cfg).model.K
        ordinary = make(recipe, ground, lib=common.taxa(["pine"]), **cfg).model.K
        assert short.max() > ordinary.max()
        assert short.sum() == pytest.approx(ordinary.sum())
        assert cfg["dispersal"] == "two_dt"
        assert lib.taxa["pine"] == {
            **original, "disp_m": dict(original["disp_m"], value=16., method="prior", src="prior")
        }
        raise Ready

    monkeypatch.setattr(common, "make", inspect)
    with pytest.raises(Ready):
        runpy.run_path(str(BENCH))
    assert common.taxa(["pine"]).value("disp_m")[0] == 64


def test_seedbed_checks_restored_seedlings(monkeypatch, tmp_path):
    _setup_bench(monkeypatch, tmp_path, bed="quarter", mean=4, side=24)
    monkeypatch.setenv("COUNT", "standing")
    monkeypatch.setenv("DEATH", "0.19")
    with pytest.raises(ValueError, match="after restoring deaths"):
        runpy.run_path(str(BENCH))


def test_local_flight_splits_only_pine_and_conserves_seed():
    from weald.ground.synthetic import SyntheticGround

    g = SyntheticGround.sites([{}], patches=1, cell_m=25.)

    def kernel(local):
        return common.runner("bins", g, lib=common.taxa(["birch", "pine"]), dispersal="two_dt",
                             pine_local=local, support_m=500.).model.K

    ordinary, short, mixed = kernel(None), kernel((12., 1.)), kernel((12., .9))
    np.testing.assert_array_equal(mixed[0], ordinary[0])
    assert short[1].max() > mixed[1].max() > ordinary[1].max()
    np.testing.assert_allclose(mixed[1], .9 * short[1] + .1 * ordinary[1])
    np.testing.assert_allclose(mixed.sum((1, 2)), 1.)
    for invalid in ((0., .9), (64., .9), (12., np.nan), (12., 1.1)):
        with pytest.raises(ValueError, match="pine_local"):
            kernel(invalid)
    with pytest.raises(ValueError, match="pine_local"):
        common.runner("bins", g, lib=common.taxa(["pine"]), dispersal="none", pine_local=(12., .9))
