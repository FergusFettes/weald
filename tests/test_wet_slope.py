import numpy as np
import pytest

from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.run.boxes import BOG
from weald.taxa.library import load

KINDS = ["birch", "pine", "hazel", "alder"]


class _Water:
    def __init__(self, g, depth, base=0.2):
        self.g, self.depth, self.base = g, depth, base

    def __getattr__(self, k):
        return getattr(self.g, k)

    def forcing(self, years):
        f = dict(self.g.forcing(years))
        sh = np.shape(f["site_fraction"])
        f["water_depth"] = np.broadcast_to(np.asarray(self.depth, float), sh + (12,)).copy()
        f["base_status"] = np.full(sh, self.base)
        return f


def _drv(depth, slope, base=0.2, **kw):
    import jax.numpy as jnp
    g = _Water(SyntheticGround.sites([{"t_mean": 8.0, "precip": 1200}], patches=1), depth, base)
    r = runner("bins", g, lib=load("british15").subset(KINDS), seeds_per_tree=tuple((k, 1.0) for k in KINDS), wet_slope=slope, **kw)
    st = r.init_state(0)
    f = {k: jnp.asarray(v)[0] for k, v in g.forcing(range(0, 1)).items()}
    full = st["frac"].shape + (r.model.T,)
    drv = {"est_ok": jnp.ones(full), "f_wet": jnp.full(full, 0.5)}
    out = r.model._wet(f, r.params, None, full, jnp.float64, drv, f["base_status"])
    i = {k: r.lib.names.index(k) for k in KINDS}
    c = int(np.argmax(np.asarray(st["frac"])[0, 0]))
    return {k: {q: float(np.asarray(v)[0, 0, c, i[k]]) for q, v in out.items()} for k in KINDS}


def test_pine_and_birch_grow_by_depth_and_enter_where_today_bars_them():
    today, kind, hard = _drv(0.1, None), _drv(0.1, "kind"), _drv(0.1, "hard")
    assert today["pine"]["est_ok"] == 0 and today["birch"]["est_ok"] == 0  # water within 0.3 m all season: today's door
    assert kind["pine"]["f_wet"] == pytest.approx(0.6) and kind["birch"]["f_wet"] == pytest.approx(0.65)  # fed ground, base 0.2
    assert kind["pine"]["est_ok"] == pytest.approx(0.65) and hard["pine"]["est_ok"] == pytest.approx(0.58 + 0.42 * 0.03 / 0.28)
    assert _drv(0.1, "kind", base=0.1)["pine"]["f_wet"] == pytest.approx(0.8)  # unfed peat
    assert hard["pine"]["flood_hazard"] == 0 and _drv(0.0, "hard")["pine"]["flood_hazard"] == pytest.approx(rates.WET_HAZARD)
    assert _drv(0.0, "kind")["pine"]["flood_hazard"] == 0


def test_hazel_keeps_todays_rule_at_the_hard_end_and_takes_pines_fed_curve_at_the_kind_end_alder_keeps_todays_at_both():
    today, kind, hard = _drv(0.1, None), _drv(0.1, "kind"), _drv(0.1, "hard")
    same = lambda x, y: {q: x.get(q, 0.5) for q in ("est_ok", "f_wet", "flood_hazard")} == {q: y.get(q, 0.5) for q in ("est_ok", "f_wet", "flood_hazard")}
    assert same(hard["hazel"], today["hazel"]) and same(hard["alder"], today["alder"]) and same(kind["alder"], today["alder"])
    assert kind["hazel"]["f_wet"] == pytest.approx(0.6) and kind["hazel"]["est_ok"] == pytest.approx(0.65)


def test_months_are_capped_before_the_mean():
    wd = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 2.0, 0.0, 0.0, 0.0])  # April-May at 0, June-September at 2 m
    out = _drv(wd, "kind")
    assert out["pine"]["f_wet"] == pytest.approx(float(rates.wet_slope_growth(1.0 / 3.0, rates.WET_SLOPE_GROWTH[("pine", "fed")])))


def test_wet_slope_needs_the_limits_rule():
    g = SyntheticGround.sites([{}], patches=1)
    with pytest.raises(ValueError, match="needs wet_rule limits"):
        runner("bins", g, lib=load("british15").subset(KINDS), seeds_per_tree=tuple((k, 1.0) for k in KINDS), wet_slope="kind", wet_rule="graded")


def test_shared_hard_entry_changes_only_birch_entry():
    hard, shared = _drv(0.05, "hard"), _drv(0.05, "hard_shared")
    assert hard["birch"]["est_ok"] == pytest.approx(0.03 + 0.55 * 5 / 7)
    assert shared["birch"]["est_ok"] == pytest.approx(0.58)
    hard["birch"]["est_ok"] = hard["pine"]["est_ok"]
    assert shared == hard


@pytest.mark.parametrize(("shoulder", "summer", "late"), [(0.07, 0.01, 0.03 + 0.55 / 7), (0.03, 0.09, 0.61)])
def test_hard_mean_changes_only_birch_entry_months(shoulder, summer, late):
    depth = np.full(12, shoulder)
    depth[6:8] = summer
    hard, mean, shared = (_drv(depth, rule) for rule in ("hard", "hard_mean", "hard_shared"))
    assert hard["birch"]["est_ok"] == pytest.approx(late)
    assert shared["birch"]["est_ok"] == pytest.approx(0.58)
    assert mean["birch"]["est_ok"] == pytest.approx(0.03 + 0.55 * 5 / 7)
    hard["birch"]["est_ok"] = shared["birch"]["est_ok"] = mean["birch"]["est_ok"]
    assert hard == mean == shared


@pytest.mark.parametrize("depth", (0.1, 0.35))
def test_shared_entry_agrees_on_constant_water_below_the_birch_bend(depth):
    hard, shared = _drv(depth, "hard"), _drv(depth, "hard_shared")
    assert hard["birch"]["est_ok"] == pytest.approx(shared["birch"]["est_ok"])


@pytest.mark.parametrize(("depth", "pine", "birch"), [(0, 0, 0.30), (0.07, 0.2, 0.44), (0.35, 1, 1)])
def test_planted_changes_only_pine_and_birch_entry(depth, pine, birch):
    hard, planted = _drv(depth, "hard"), _drv(depth, "planted")
    for kind, expected in (("pine", pine), ("birch", birch)):
        assert planted[kind]["est_ok"] == pytest.approx(expected)
        hard[kind]["est_ok"] = planted[kind]["est_ok"]
    assert planted == hard


def test_planted_uses_capped_may_to_october_for_both():
    depth = np.zeros(12)
    depth[9] = 2
    out = _drv(depth, "planted")
    for k in ("pine", "birch"):
        assert out[k]["est_ok"] == pytest.approx(float(rates.wet_slope_entry(0.5 / 6, rates.PLANTED_ENTRY[k])))


def test_the_presets_two_wet_guesses_leave_bog_and_dry_ground_to_the_bit():
    new = {k: v for k, v in BOG["thin"].items() if k != "wet_slope"}
    old = new | {"wet_slope_guess_fed": new["wet_slope_guess"]}
    for depth, base in ((0.2, 0.1), (3.0, 0.1), (3.0, 0.3)):
        assert _drv(depth, "hard", base, **new) == _drv(depth, "hard", base, **old)
    assert _drv(0.2, "hard", 0.2, **new)["pine"]["f_wet"] < _drv(0.2, "hard", 0.2, **old)["pine"]["f_wet"]


def test_the_fed_guess_holds_off_very_poor_ground_alone():
    bog, plain = 0.1, 0.3
    one, two = dict(wet_slope_guess=0.3), dict(wet_slope_guess=0.3, wet_slope_guess_fed=0.1)
    assert _drv(0.2, "hard", bog, **two) == _drv(0.2, "hard", bog, **one)
    assert _drv(0.2, "hard", plain, **two) == _drv(0.2, "hard", plain, wet_slope_guess=0.1)
    assert _drv(0.2, "hard", plain, **two)["pine"]["f_wet"] < _drv(0.2, "hard", plain, **one)["pine"]["f_wet"]
    with pytest.raises(ValueError, match="beside wet_slope_guess"):
        _drv(0.2, "hard", plain, wet_slope_guess_fed=0.1)
