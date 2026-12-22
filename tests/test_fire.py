import jax.numpy as jnp
import numpy as np
import pytest

from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates


class FireGround(SyntheticGround):
    burned: float = 0.0
    kw: float = 0.0

    def forcing(self, years):
        f = super().forcing(years)
        shape = (len(years),) + self.grid.shape
        return f | {"burned": np.full(shape, self.burned), "fire_intensity": np.full(shape, self.kw)}


def ground(burned=0.0, kw=0.0):
    g = FireGround.sites([{}, {"wetness": 0.5}], patches=3)
    g.burned, g.kw = burned, kw
    return g


@pytest.mark.parametrize("rep", ["individuals", "bins"])
def test_zero_fire_fields_give_the_same_bits_as_none(rep):
    a = runner(rep, ground(), seed_rain=1.0, disturbance="fire").run(range(40), seed=3)
    b = runner(rep, SyntheticGround.sites([{}, {"wetness": 0.5}], patches=3), seed_rain=1.0,
               disturbance="none").run(range(40), seed=3)
    for k in a[0]:
        assert np.array_equal(np.asarray(a[0][k]), np.asarray(b[0][k])), k
    assert np.array_equal(np.asarray(a[1]), np.asarray(b[1]))


def test_fire_kills_and_counts_as_deaths():
    run = runner("bins", ground(1.0, 3000.0), seed_rain=1.0, disturbance="fire", number="expected")
    st, raw, _ = run.run(range(30), seed=1)
    calm = runner("bins", ground(), seed_rain=1.0, disturbance="fire", number="expected").run(range(30), seed=1)
    stems = raw[..., 0].sum()
    assert stems < calm[1][..., 0].sum()


def test_death_curve_matches_palimpsest_table():
    """palimpsest-v0: a 35 cm pine and a 35 cm birch at 200 kW/m die at about 33 and 32 %."""
    for f, slope, b0, want in ((0.11, 0.0292, 0.2632, 0.33), (0.094, 0.0347, 0.1086, 0.32)):
        p = {"fire_f": f, "bark_slope": slope, "bark_0": b0, "h_max": 30.0}
        h = jnp.asarray(25.0)
        d = float(rates.dbh(h, 30.0))
        p["d0"] = 35.0 - d
        assert float(rates.fire_death(h, p, 200.0)) == pytest.approx(want, abs=0.06)


def test_burn_call_equals_expected_kill():
    run = runner("bins", SyntheticGround.sites([{}], patches=1), disturbance="fire", number="expected",
                 disturbance_interval=None)
    st = run.init_state(0)
    st, _ = run.plant(st, "beech", 100, 12.0)
    st2, killed = run.burn(st, 0.5, 500.0)
    m = run.model
    h, n, pe, _ = m._elements(st, m.live(run.params))
    want = float((n * 0.5 * rates.fire_death(h, pe, 500.0)).sum())
    assert float(killed.sum()) == pytest.approx(want, rel=1e-9)
    assert float(np.asarray(st2["n"]).sum()) == pytest.approx(float(np.asarray(st["n"]).sum()) - want, rel=1e-9)


def test_storm_is_not_built():
    with pytest.raises(ValueError):
        runner("bins", SyntheticGround.sites([{}], patches=1), disturbance="storm")
