"""The knock-outs of experiments/oak_stops.py: one rule each, oak alone, and the light curve with its stop moved."""

import sys
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments"))
import oak_stops as stops

from weald.processes import rates

NAMES = ["oak", "birch", "beech"]


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.setattr(rates, "light_response_94", rates.light_response_94)
    mort = [lambda R, drv, p: 0.2 + 0 * R, lambda R, drv, p: 0.3 + 0 * R]
    return SimpleNamespace(
        params={"young_m2": jnp.ones(3), "kla94": jnp.array([9.0, 9.0, 1.0])},
        cfg=SimpleNamespace(mortality=("slow_growth_forclim", "shade_young")), model=SimpleNamespace(mort=mort))


@pytest.mark.parametrize("arm, left", [("oak_stopped", [0.0, 0.3]), ("oak_shade", [0.2, 0.0])])
def test_one_rule_off_for_young_oaks(runner, arm, left):
    stops.knock_out(runner, NAMES, (arm,))
    got = lambda kind, d: [float(m(jnp.ones(1), {"dbh": jnp.array([d])}, {k: v[jnp.array([kind])] for k, v in runner.params.items()})[0]) for m in runner.model.mort]  # noqa: E731
    assert np.allclose(got(0, 10.0), left)
    assert np.allclose(got(0, 25.0), [0.2, 0.3]) and np.allclose(got(1, 10.0), [0.2, 0.3])


def test_oak_alone_grows_below_eight_percent(runner):
    light = jnp.array([0.049, 0.06, 0.3])[:, None]
    was = np.asarray(rates.light_response_94(light, runner.params["kla94"]))
    stops.knock_out(runner, NAMES, ("oak_light5",))
    now = np.asarray(rates.light_response_94(light, runner.params["kla94"]))
    assert np.allclose(now[:, 1:], was[:, 1:])
    assert was[1, 0] == 0 and now[0, 0] == 0 and now[1, 0] > 0 and now[2, 0] > was[2, 0]


@pytest.mark.parametrize("kla", [1.0, 6.0, 9.0])
def test_the_curve_is_the_models_at_its_own_stop(kla):
    light = jnp.linspace(0, 1, 50)
    assert np.allclose(stops.curve_at(light, kla, 0.08), rates.light_response_94(light, kla))
