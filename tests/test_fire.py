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


def _p_at(bark_cm, s, f=0.11, h=25.0):
    """(p, kw) so fire_death sees exactly bark_cm of bark and crown share s scorched."""
    crown = h / 3
    kw = ((h - crown + s * crown) / f) ** (1 / 0.667)
    return {"fire_f": f, "bark_slope": 0.0, "bark_0": bark_cm, "h_max": 30.0}, kw


def test_ryan1988_is_the_exact_source_conversion():
    """Reinhardt & Ryan 1988 (Fire Mgmt Notes 49(4) p. 31), bark inches, crown volume percent,
    against the module in cm and fractions; thick bark is capped at the quadratic's vertex."""
    import math

    def source(bark_cm, s):
        b_in = min(bark_cm / 2.54, 4.862 / (2 * 1.156))
        return 1 / (1 + math.exp(-(1.466 - 4.862 * b_in + 1.156 * b_in**2 + 0.000535 * (100 * s) ** 2)))

    assert rates.RR == (-1.466, 4.862 / 2.54, -1.156 / 2.54**2, -0.000535 * 100**2)
    for bark, s in ((0.3, 0.0), (1.0, 0.5), (2.5, 0.8), (8.0, 0.5)):
        p, kw = _p_at(bark, s)
        got = float(rates.fire_death(jnp.asarray(25.0), {k: jnp.asarray(v) for k, v in p.items()}, kw))
        assert got == pytest.approx(source(bark, s), abs=1e-9), (bark, s)


def test_ryan_amman1994_matches_hood_eq1():
    """Ryan & Amman 1994 eq. 1 (as Hood et al. 2007 eq. 1): bark cm, crown volume percent; no cap needed."""
    import math

    def source(bark_cm, s):
        return 1 / (1 + math.exp(-1.941 + 6.316 * (1 - math.exp(-0.3937 * bark_cm)) - 0.000535 * (100 * s) ** 2))

    for bark, s in ((0.3, 0.0), (1.0, 0.5), (8.0, 0.5)):
        p, kw = _p_at(bark, s)
        got = float(rates.fire_death(jnp.asarray(25.0), {k: jnp.asarray(v) for k, v in p.items()}, kw, "ryan_amman1994"))
        assert got == pytest.approx(source(bark, s), abs=2e-4), (bark, s)
    p, kw = _p_at(1.0, 0.5)
    with pytest.raises(ValueError, match="fire curve"):
        rates.fire_death(jnp.asarray(25.0), {k: jnp.asarray(v) for k, v in p.items()}, kw, "nope")


def test_fire_curve_setting_runs_the_1994_curve_through_the_model():
    run = runner("bins", SyntheticGround.sites([{}], patches=1), disturbance="fire", number="expected",
                 disturbance_interval=None, fire_curve="ryan_amman1994")
    st = run.init_state(0)
    st, _ = run.plant(st, "beech", 100, 12.0)
    _, killed = run.burn(st, 0.5, 500.0)
    m = run.model
    h, n, pe, _ = m._elements(st, m.live(run.params))
    want = float((n * 0.5 * rates.fire_death(h, pe, 500.0, "ryan_amman1994")).sum())
    assert float(killed.sum()) == pytest.approx(want, rel=1e-9)
    with pytest.raises(ValueError, match="fire_curve"):
        runner("bins", SyntheticGround.sites([{}], patches=1), disturbance="fire", fire_curve="nope")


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
