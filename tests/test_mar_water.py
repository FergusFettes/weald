import runpy
import sys
from pathlib import Path

import numpy as np
import pytest

from weald.bench import common
from weald.run.boxes import BOG

BENCH = Path(__file__).parents[1] / "bench_box" / "mar_lodge.py"


@pytest.mark.parametrize("depth", [None, [0.07], list(np.arange(12) / 100)])
def test_mar_water_reaches_the_selected_class(monkeypatch, tmp_path, depth):
    gusts = tmp_path / "calm.npz"
    np.savez(gusts, g50_9=30., gust_9_1=np.zeros(30))
    monkeypatch.setenv("GUSTS", str(gusts))
    monkeypatch.delenv("BITES", raising=False)
    monkeypatch.setenv("SIDE", "2")
    args = [] if depth is None else [",".join(map(str, depth))]
    monkeypatch.setattr(sys, "argv", [str(BENCH), "derry", "low", "1", *args])

    class Ready(Exception):
        pass

    def inspect(recipe, ground, **cfg):
        f = ground.forcing(range(4, 7))
        if depth is None:
            assert "water_depth" not in f and "wet_slope" not in cfg
        else:
            assert BOG["thin"].items() <= cfg.items()
            np.testing.assert_array_equal(f["water_depth"], np.broadcast_to(depth, (3, 2, 2, 1, 12)))
        raise Ready

    monkeypatch.setattr(common, "make", inspect)
    with pytest.raises(Ready):
        runpy.run_path(str(BENCH))


@pytest.mark.parametrize(("glen", "depth"), [("lui", "0.07"), ("derry", "nan"), ("derry", "-0.05"), ("derry", "0.1,0.2")])
def test_bad_depth_refused_before_loading_gusts(monkeypatch, glen, depth):
    monkeypatch.setattr(sys, "argv", [str(BENCH), glen, "low", "1", depth])
    with pytest.raises(ValueError):
        runpy.run_path(str(BENCH))
