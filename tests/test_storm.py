import jax.numpy as jnp
import numpy as np
import pytest

from weald.bench.common import runner
from weald.core.model import Config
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


@pytest.mark.parametrize("spread", [-0.01, rates.GALES_SIGMA, rates.GALES_SIGMA + 0.01, np.nan])
def test_storm_spread_must_leave_tree_variance(spread):
    with pytest.raises(ValueError, match="storm_spread.*GALES_SIGMA"):
        Config(storm_spread=spread)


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
    with pytest.raises(ValueError, match="gust"):  # no gust field: refused, not run calm
        runner(rep, g, seed_rain=1.0, disturbance="storm").run(range(2), seed=1)
    none = runner(rep, g, seed_rain=1.0, disturbance="none").run(range(80), seed=1)[1]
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
    stormy = runner(rep, _Gusty(g, lambda y: 65.0 if y == 79 else 25.0), seed_rain=1.0, disturbance="storm", storm_rule=rule)
    raw = np.asarray(stormy.run(range(80), seed=1)[1])
    i = RAW.index("deaths")
    assert raw[-1, ..., i].sum() > none[-1, ..., i].sum()


@pytest.mark.parametrize("rep", ["bins", "individuals"])
def test_gales_compact_equals_dense_in_a_storm_year(rep):
    g = _Gusty(SyntheticGround.landform("island", n=12), lambda y: 45.0 if y == 24 else 20.0)
    out = [runner(rep, g, compact=c, seed_rain=1.0, disturbance="storm").run(range(25), seed=3) for c in (False, True)]
    (sa, ra, _), (sb, rb, _) = out
    assert np.isfinite(np.asarray(ra)).all()
    assert np.array_equal(np.asarray(ra), np.asarray(rb))
    for k in sa:
        assert np.array_equal(np.asarray(sa[k]), np.asarray(sb[k])), k


@pytest.mark.parametrize("compact", [False, True])
def test_gales_low_cell_beside_a_tall_one_loses_less(compact):
    g = _Gusty(SyntheticGround.sites([{}, {}], patches=1), lambda y: 45.0)
    lost = []
    for tall in (0.0, 200.0):
        run = runner("bins", g, seed_rain=0.0, disturbance="storm", number="expected", disturbance_interval=None,
                     compact=compact)
        st = run.init_state(0)
        shape = g.grid.shape
        st, _ = run.plant(st, "beech", np.array([tall, 0.0]).reshape(shape), 30.0)
        st, _ = run.plant(st, "beech", np.array([0.0, 200.0]).reshape(shape), 16.0)
        raw = np.asarray(run.run(range(1), state=st, seed=1)[1])
        lost.append(raw[0].reshape(2, -1, len(RAW))[1, :, RAW.index("deaths")].sum())
    assert lost[1] < lost[0]


@pytest.mark.parametrize("rep", ["bins", "individuals"])
def test_blow_call_fells_what_it_reports(rep):
    run = runner(rep, SyntheticGround.sites([{}, {}], patches=1), disturbance="storm", disturbance_interval=None)
    st = run.init_state(0)
    st, _ = run.plant(st, "pine", 50.0, 25.0)
    calm, none = run.blow(st, 0.0)
    assert float(np.asarray(none).sum()) == 0.0
    st2, felled = run.blow(st, 75.0, seed=1, year=3)
    lost = float(np.asarray(st["n"]).sum() - np.asarray(st2["n"]).sum())
    assert float(np.asarray(felled).sum()) == pytest.approx(lost) and lost > 0


@pytest.mark.parametrize("rep", ["bins", "individuals"])
def test_felled_is_a_part_of_deaths_and_zero_without_storms(rep):
    g = SyntheticGround.sites([{}], patches=4)
    f, d = RAW.index("felled"), RAW.index("deaths")
    calm = np.asarray(runner(rep, g, seed_rain=1.0, disturbance="none").run(range(60), seed=1)[1])
    assert (calm[..., f] == 0).all()
    raw = np.asarray(runner(rep, _Gusty(g, lambda y: 45.0 if y == 59 else 0.0), seed_rain=1.0, disturbance="storm").run(range(60), seed=1)[1])
    assert (raw[..., f] <= raw[..., d] + 1e-9).all() and raw[-1, ..., f].sum() > 0
    assert np.array_equal(raw[..., :d + 1][:-1], calm[..., :d + 1][:-1])


def test_gales_tiled_equals_untiled():
    g = _Gusty(SyntheticGround.landform("island", n=8), lambda y: 45.0 if y % 10 == 9 else 0.0)
    kw = dict(seed_rain=0.5, disturbance="storm", storm_rule="gales", observe="domain")
    a = runner("bins", g, **kw).run(range(40), seed=2)[1]
    b = runner("bins", g, tiles=(2, 2), **kw).run(range(40), seed=2)[1]
    assert np.allclose(a, b)


@pytest.mark.parametrize("rule", ["gales", "lift"])
def test_gleyed_ground_fells_more_and_a_part_of_it_lies_between(rule):
    r = runner("bins", SyntheticGround.sites([{}], patches=4), seed_rain=1.0, storm_rule=rule)
    s = r.run(range(100), seed=1)[0]
    gust = 65.0 if rule == "gales" else 38.0
    felled = lambda **k: r.blow(s, gust, seed=3, **k)[1].sum()  # noqa: E731
    free, none, half, wet = felled(), felled(gleyed=0.0 * np.ones(r.grid.shape)), felled(gleyed=0.5 * np.ones(r.grid.shape)), felled(gleyed=np.ones(r.grid.shape))
    assert free == none and free < half < wet


def test_gleyed_ground_is_heard_in_the_yearly_storm_as_by_hand_and_absent_changes_nothing():
    inner = _Gusty(SyntheticGround.sites([{}], patches=4), lambda y: 60.0 if y == 79 else 0.0)

    class Wet(_Gusty):
        def forcing(self, years):
            f = super().forcing(years)
            if self.share == "B":
                return f | {"creg_soil": np.full_like(f["site_fraction"], rates.CREG_SOIL["B"], dtype=float)}
            return f | {"gleyed": np.full((len(years), *self.grid.shape), self.share)}

    out = {}
    for share in (None, 0.0, 1.0, "B"):
        g = inner if share is None else Wet(inner.inner, inner.gust)
        g.share = share
        out[share] = np.asarray(runner("bins", g, seed_rain=1.0, disturbance="storm", storm_rule="gales").run(range(80), seed=1)[1])
    i = RAW.index("felled")
    np.testing.assert_array_equal(out["B"], out[1.0])
    assert np.array_equal(out[None], out[0.0]) and out[1.0][-1, ..., i].sum() > out[0.0][-1, ..., i].sum()


@pytest.mark.parametrize("rep", ["bins", "individuals"])
def test_gleyed_ground_compact_equals_dense(rep):
    class Wet(_Gusty):
        def forcing(self, years):
            share = np.linspace(0, 1, int(np.prod(self.grid.shape))).reshape(self.grid.shape)
            return super().forcing(years) | {"gleyed": np.broadcast_to(share, (len(years), *self.grid.shape)).copy()}

    g = Wet(SyntheticGround.landform("island", n=12), lambda y: 45.0 if y == 24 else 20.0)
    (sa, ra, _), (sb, rb, _) = [runner(rep, g, compact=c, seed_rain=1.0, disturbance="storm").run(range(25), seed=3) for c in (False, True)]
    assert np.array_equal(np.asarray(ra), np.asarray(rb))
    for k in sa:
        assert np.array_equal(np.asarray(sa[k]), np.asarray(sb[k])), k


def test_a_rule_without_anchorage_refuses_gleyed_ground():
    r = runner("bins", SyntheticGround.sites([{}], patches=2), seed_rain=1.0, storm_rule="quine")
    s = r.run(range(20), seed=1)[0]
    with pytest.raises(ValueError, match="anchorage"):
        r.blow(s, 38.0, gleyed=np.ones(r.grid.shape))


def test_storm_and_reset_together_clear_stands_and_fell_in_gales():
    g = SyntheticGround.sites([{}], patches=4)
    i = RAW.index("reset")
    reset = np.asarray(runner("bins", g, seed_rain=1.0, disturbance="reset", disturbance_interval=30.0).run(range(80), seed=1)[1])
    kw = dict(seed_rain=1.0, disturbance="storm+reset", reset_besides_wind=30.0)
    with pytest.raises(ValueError, match="gust"):  # no gust field: refused
        runner("bins", g, **kw).run(range(2), seed=1)
    assert reset[..., i].sum() > 0
    gusty = _Gusty(g, lambda y: 45.0 if y == 79 else 25.0)
    storm = np.asarray(runner("bins", gusty, seed_rain=1.0, disturbance="storm", storm_rule="quine").run(range(80), seed=1)[1])
    both = np.asarray(runner("bins", gusty, storm_rule="quine", **kw).run(range(80), seed=1)[1])
    j = RAW.index("felled")
    assert both[..., i].sum() > 0 and both[-1, ..., j].sum() > 0 and storm[..., i].sum() == 0
    with pytest.raises(ValueError, match="reset_besides_wind"):
        runner("bins", g, seed_rain=1.0, disturbance="storm+reset")


@pytest.mark.parametrize("share", [0.5, 1e-9])
def test_gales_on_the_live_trees_alone_change_nothing(share):
    """live_pool: as without it, whether the pool holds every live tree or is too small and the whole grid is worked."""
    g = _Gusty(SyntheticGround.sites([{}, {}], patches=4), lambda y: 40.0 if y % 5 == 4 else 0.0)
    kw = dict(seed_rain=1.0, disturbance="storm", storm_spread=0.18, slots=256)
    (sa, ra, _), (sb, rb, _) = [runner("individuals", g, live_pool=v, **kw).run(range(30), seed=3) for v in (None, share)]
    np.testing.assert_array_equal(np.asarray(ra), np.asarray(rb))
    for k in sa:
        np.testing.assert_array_equal(np.asarray(sa[k]), np.asarray(sb[k]), err_msg=k)
    assert np.asarray(ra)[..., RAW.index("felled")].sum() > 0


@pytest.mark.parametrize("rule", ["lift", "gales"])
def test_anchorage_fields_and_stand_ins(rule, capsys):
    from weald.ground.contract import FIELDS

    class Soil(_Gusty):
        def forcing(self, years):
            f = super().forcing(years)
            return f | {"creg_soil": np.full_like(f["gust"], rates.CREG_SOIL["C"])}

    g = Soil(SyntheticGround.sites([{}], patches=2), lambda y: 35.0)
    r = runner("bins", g, disturbance="storm", storm_rule=rule)
    f = r.forcing(range(2))
    assert "gleyed=0" in r.settings and "creg_soil=" not in r.settings
    assert r.settings in capsys.readouterr().err
    assert FIELDS["creg_soil"][-1] == "class"
    assert f["creg_soil"].shape == f["site_fraction"].shape
    np.testing.assert_allclose(f["creg_soil"], rates.CREG_SOIL["C"])
