import numpy as np
import pytest

from weald.bench.harness import Target, score
from weald.ground.contract import Grid, Ownership, check_ground
from weald.ground.synthetic import SyntheticGround
from weald.observe import table as obs
from weald.run.null import run_null

TARGETS = [
    Target("basal area", "ba_m2ha", 20, 60),
    Target("stems", "stems_ha", 200, 3000),
    Target("dominant", "dominant", allowed=("oak", "beech")),
]


def test_synthetic_forcing_is_pure_and_stacked():
    g = SyntheticGround.landform("catena", n=8, t_sd=1.0, p_cv=0.2, seed=3)
    a = g.forcing(range(10, 13))
    b = g.forcing(range(11, 12))
    assert a["t_cold"].shape == (3, 8, 8)
    assert a["tas"].shape == (3, 8, 8, 12)
    np.testing.assert_array_equal(a["moisture"][1], b["moisture"][0])
    np.testing.assert_allclose(a["site_fraction"].sum(-1), 1.0)


@pytest.mark.parametrize("kind", ["flat", "ramp", "catena", "valley", "island"])
def test_landforms(kind):
    g = SyntheticGround.landform(kind, n=16)
    f = g.forcing(range(1))
    assert np.all((f["moisture"] >= 0) & (f["moisture"] <= 1))
    assert np.all(f["site_fraction"] >= -1e-12)


def test_missing_supplied_field_is_an_error():
    class Bare:
        grid = Grid(2, 2, 10.0)

        def static(self):
            return {}

        def forcing(self, years):
            return {"t_cold": np.zeros((1, 2, 2))}

        def accept(self, year, fields):
            pass

    with pytest.raises(ValueError, match="does not supply"):
        check_ground(Bare(), Ownership(water="supplied"), range(1))
    with pytest.raises(ValueError):
        Ownership(water="sometimes")


def test_do_nothing_model_scores_zero(tmp_path):
    g = SyntheticGround.sites([{"t_mean": 9}, {"t_mean": 5}], patches=2)
    df = run_null(g, range(50), ["oak", "beech"])
    p = obs.write(df, tmp_path / "null.parquet")
    res, s = score(obs.read(p), TARGETS)
    assert s["score"] == 0 and s["closeness"] == 0
    assert len(res) == 3
