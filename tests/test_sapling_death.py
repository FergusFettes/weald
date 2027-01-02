"""experiments/sapling_death.py counts deaths apart and leaves their sum alone."""

import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments"))
import sapling_death as sap

from weald.core import model as core
from weald.processes import rates, registry


@dataclass(frozen=True)
class Cfg:
    mortality: tuple = ("background_max_age", "slow_growth_forclim", "shade_young")


@pytest.mark.parametrize("band", ["under", "over"])
def test_the_split_adds_up(band, monkeypatch):
    monkeypatch.setattr(core, "CAUSE_OF", dict(core.CAUSE_OF))
    monkeypatch.setattr(rates, "STUMP_LEFT", dict(rates.STUMP_LEFT))
    monkeypatch.setitem(registry.REGISTRY, "mortality", dict(registry.REGISTRY["mortality"]))
    d = jnp.array([1.0, 3.9, 4.0, 12.0, 30.0])
    fns = [lambda R, drv, p: 0.01 + 0 * R, lambda R, drv, p: 0.3 + 0 * R, lambda R, drv, p: 0.05 + 0 * R]
    r = SimpleNamespace(model=SimpleNamespace(cfg=Cfg(), mort=fns))
    sap.split(r, band)
    R, p = jnp.array([0.0, 0.5, 0.0, 0.5, 0.0]), {"_R_out": jnp.array([0.5, 0.0, 0.5, 0.5, 0.5])}
    got = dict(zip(r.model.cfg.mortality, (np.asarray(m(R, {"dbh": d}, p)) for m in r.model.mort)))
    assert np.allclose(sum(got.values()), 0.36)
    inside = np.array([1, 1, 0, 0, 0] if band == "under" else [0, 0, 1, 1, 0])
    by_r = np.array([0, 1, 0, 0, 0] if band == "under" else [0, 0, 1, 0, 0])
    assert np.allclose(got["count_shade"], 0.05 * inside)
    assert np.allclose(got["count_r"], 0.3 * by_r)
    assert np.allclose(got["count_width"], 0.3 * (inside - by_r))
