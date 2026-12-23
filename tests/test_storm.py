import jax.numpy as jnp
import numpy as np
import pytest

from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.run.runner import RAW


class _Gusty:
    """A ground adding the year's gust (and gust_50) to the inner forcing."""

    def __init__(self, inner, gust, gust_50=None):
        self.inner, self.grid, self.classes, self.gust, self.gust_50 = inner, inner.grid, inner.classes, gust, gust_50

    def static(self):
        return self.inner.static()

    def forcing(self, years):
        f = self.inner.forcing(years)
        g = np.asarray([self.gust(y) for y in years], float)[:, None, None]
        f = f | {"gust": np.broadcast_to(g, (len(years),) + self.grid.shape).copy()}
        if self.gust_50 is not None:
            f["gust_50"] = np.full((len(years),) + self.grid.shape, self.gust_50)
        return f

    def accept(self, year, fields):
        pass


def test_fall_curve():
    h = np.array([3.0, 12.5, 25.0])
    assert np.allclose(rates.storm_fall(h, 30.0), 0.0)
    assert np.allclose(rates.storm_fall(h, 40.0), [0.0, 0.025, 0.05])
    assert float(rates.storm_fall(25.0, 45.0)) == pytest.approx(0.05 * 1.5**2)
    # an adapted place judges the same gust as weaker; the start never drops below 30
    assert float(rates.storm_fall(25.0, 40.0, 45.0, 1.0)) < float(rates.storm_fall(25.0, 40.0))
    assert float(rates.storm_fall(25.0, 40.0, 30.0, 1.0)) == float(rates.storm_fall(25.0, 40.0))


@pytest.mark.parametrize("rep", ["bins", "individuals"])
def test_storm_fells_trees_and_calm_years_change_nothing(rep):
    g = SyntheticGround.sites([{}], patches=4)
    calm = runner(rep, g, seed_rain=1.0, disturbance="storm").run(range(80), seed=1)[1]
    none = runner(rep, g, seed_rain=1.0, disturbance="none").run(range(80), seed=1)[1]
    assert np.array_equal(np.asarray(calm), np.asarray(none))  # no gust field: no storm
    still = runner(rep, _Gusty(g, lambda y: 25.0), seed_rain=1.0, disturbance="storm", storm_rule="quine").run(range(80), seed=1)[1]
    assert np.array_equal(np.asarray(still), np.asarray(none))
    stormy = runner(rep, _Gusty(g, lambda y: 45.0 if y == 79 else 25.0), seed_rain=1.0, disturbance="storm", storm_rule="quine")
    raw = np.asarray(stormy.run(range(80), seed=1)[1])
    i = RAW.index("deaths")
    assert raw[-1, ..., i].sum() > np.asarray(none)[-1, ..., i].sum()


def test_lift_half_at_reference_and_rises_with_height_and_gust():
    from weald.processes import rates
    h = jnp.array([5.0, rates.STORM_LIFT_H50, 20.0])
    p = rates.storm_fall_lift(h, rates.STORM_LIFT_GUST)
    assert abs(float(p[1]) - 0.5) < 1e-6 and float(p[0]) < 0.5 < float(p[2])
    assert float(rates.storm_fall_lift(h[0], 60.0)) > float(rates.storm_fall_lift(h[0], 40.0))
    assert float(rates.storm_fall_lift(10.0, 50.0, h_nb=10.0)) < 1e-3



@pytest.mark.parametrize("rep", ["bins", "individuals"])
@pytest.mark.parametrize("rule", ["lift", "gales"])
def test_lift_rule_fells_in_a_storm(rep, rule):
    g = SyntheticGround.sites([{}], patches=4)
    none = np.asarray(runner(rep, g, seed_rain=1.0, disturbance="none").run(range(80), seed=1)[1])
    stormy = runner(rep, _Gusty(g, lambda y: 45.0 if y == 79 else 25.0), seed_rain=1.0, disturbance="storm", storm_rule=rule)
    raw = np.asarray(stormy.run(range(80), seed=1)[1])
    i = RAW.index("deaths")
    assert raw[-1, ..., i].sum() > none[-1, ..., i].sum()
