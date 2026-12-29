import numpy as np
import pytest

from weald.bench.common import runner
from weald.core.model import CAUSES, RAW
from weald.ground.synthetic import SyntheticGround


class Everything(SyntheticGround):
    """Storm in year 59, fire in year 49, browsing every year; the second site in hard winters from year 50, the third flooded from year 40."""

    def forcing(self, years):
        f = super().forcing(years)
        f["t_cold"] = np.where((np.asarray(list(years))[:, None, None] >= 50) & (np.arange(3)[:, None] == 1), -40.0, f["t_cold"])
        y = np.asarray(list(years))[:, None, None]
        shape = (len(years),) + self.grid.shape
        return f | {"gust": np.broadcast_to(np.where(y == 59, 65.0, 0.0), shape).copy(),
                    "burned": np.broadcast_to(np.where(y == 49, 0.5, 0.0), shape).copy(),
                    "fire_intensity": np.full(shape, 2000.0),
                    "browsed": np.full(shape + (len(self.classes), self.T), 0.3),
                    "flood_days": np.broadcast_to(np.where((y >= 40) & (np.arange(3)[:, None] == 2), 200.0, 0.0), shape).copy()}


@pytest.mark.parametrize("rep", ["bins", "individuals"])
def test_causes_sum_to_deaths_with_everything_on(rep):
    g = Everything.sites([{}, {}, {}], patches=3)
    g.T = 15
    raw = np.asarray(runner(rep, g, seed_rain=1.0, disturbance="storm+fire").run(range(60), seed=1)[1])
    d = raw[..., RAW.index("deaths")]
    by = {c: raw[..., RAW.index(c)] for c in CAUSES}
    assert np.allclose(sum(by.values()), d, rtol=1e-6, atol=1e-9)
    for c in ("felled", "burnt", "browsed", "age", "flood", "cold"):
        assert by[c].sum() > 0, c
    assert (by["felled"][:-1] == 0).all() and (by["burnt"][:49] == 0).all()


def test_causes_sum_to_deaths_under_the_light_budget():
    g = SyntheticGround.sites([{}, {}, {}], patches=1, cell_m=30.0)
    raw = np.asarray(runner("individuals", g, seed_rain=1.0, growth_budget="light", light_even=True).run(range(60), seed=1)[1])
    by = sum(raw[..., RAW.index(c)] for c in CAUSES)
    assert not np.isnan(by).any()
    assert np.allclose(by, raw[..., RAW.index("deaths")], rtol=1e-6, atol=1e-9)
