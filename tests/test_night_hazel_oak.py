"""The knock-outs of experiments/night_hazel_oak.py reach the kind they name and no other."""

import sys
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments"))
import night_hazel_oak as night  # noqa: E402

from weald.processes import rates  # noqa: E402

NAMES = ["hazel", "oak", "elm", "ash", "beech", "lime"]


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.setattr(rates, "light_response", rates.light_response)  # put back after a knock-out changes it
    monkeypatch.setattr(rates, "seedling_shade", rates.seedling_shade)
    mort = [lambda R, drv, p: 0.1 + 0 * R, lambda R, drv, p: 0.2 + 0 * R]
    return SimpleNamespace(params={"young_m2": jnp.arange(1.0, 7.0)}, cfg=SimpleNamespace(mortality=("background_max_age", "slow_growth_forclim")), model=SimpleNamespace(mort=mort))


def deaths(r, kind, dbh):
    i = NAMES.index(kind)
    p = {k: v[jnp.array([i])] for k, v in r.params.items()}
    return [float(m(jnp.ones(1), {"dbh": jnp.array([dbh])}, p)[0]) for m in r.model.mort]


def test_slow_growth_spares_the_kind_and_size_named(runner):
    night.knock_out(runner, NAMES, ("oak_slow",))
    assert np.allclose(deaths(runner, "oak", 5.0), [0.1, 0.0])
    assert np.allclose(deaths(runner, "oak", 30.0), [0.1, 0.2])
    assert np.allclose(deaths(runner, "hazel", 5.0), [0.1, 0.2])


def test_young_numbers(runner):
    night.knock_out(runner, NAMES, ("oak_ten", "rivals"))
    assert np.allclose(runner.params["young_m2"], [1, 20, 0, 0, 0, 6])


def test_the_door_opens_for_oak_alone(runner):
    bar = jnp.full(len(NAMES), 0.1)
    was = rates.light_response(jnp.array([[0.05]]), bar)
    night.knock_out(runner, NAMES, ("oak_door",))
    now = rates.light_response(jnp.array([[0.05]]), bar)
    assert float(was.max()) == 0 and now.tolist() == [[0, 1, 0, 0, 0, 0]]


def test_two_arms_join():
    change, beside, out = night.parts("hazel_stool+ko_oak_door")
    assert change["sprout_taxa"] == ("hazel",) and beside == {"stool_keep": True} and out == ("oak_door",)
