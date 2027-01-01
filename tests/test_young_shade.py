"""Config.young_shade: the young's shade death by a measured curve in place of the counted one."""
import math

import numpy as np
import pytest

from weald.processes import rates


def _runner(**changes):
    from weald.bench.common import boxes_runner, taxa
    from weald.ground.synthetic import SyntheticGround
    g = SyntheticGround.sites([{"t_mean": 9.0, "precip": 900.0}], patches=2, cell_m=100.0)
    return boxes_runner(g, lib=taxa(["oak", "beech", "ash", "birch", "alder", "hazel"]), young_end="middle", seedling_end="lowland",
                        drought_slopes=g.pet_form, light_even=True, bog="thin", changes=changes)


def test_refuses_petritan_without_its_curves():
    with pytest.raises(ValueError, match="shade_death=kin"):
        _runner(young_shade="petritan")


def test_refuses_an_unknown_rule():
    with pytest.raises(ValueError, match="young_shade"):
        _runner(young_shade="guessed")


def test_petritan_takes_its_curves_when_asked():
    r = _runner(young_shade="petritan", shade_death="kin")
    h5 = dict(zip(r.lib.names, np.asarray(r.params["shade_h5"])))
    assert h5["ash"] == pytest.approx(rates.SHADE_CURVES["ash"][0], rel=1e-6)


def test_petritan_hazard_at_five_percent_is_petritan_s_own():
    """Ash's curve gives back the 40 % in three years Petritan's model has at 5 % light (p. 405)."""
    h5, s = rates.SHADE_CURVES["ash"]
    assert 1 - math.exp(-3 * h5 * math.exp(-(0.05 - rates.SHADE_L5) / s)) == pytest.approx(0.40, abs=0.01)


def test_the_counted_rule_is_gentler_for_ash_at_five_percent():
    """The preset's pair (0.05, 10) at ash's 2 m light: under a tenth of Petritan's three-year death."""
    p = rates.young_shade_p(0.05, rates.YOUNG_L0["ash"][1], 0.05, 10.0)
    assert 1 - (1 - p) ** 3 < 0.04 < 0.40


def test_measured_gives_each_kind_its_own_source_and_leaves_the_rest_counted():
    import math
    for beech, at5 in (("low", 0.02), ("high", 0.12)):
        c, a, s, on = rates.young_death_measured(["oak", "beech", "ash", "birch"], beech)
        assert list(on) == [1.0, 1.0, 1.0, 0.0]  # birch has no count: the counted rule holds
        hz = c + a * np.exp(-(0.05 - rates.SHADE_L5) / s)
        assert 1 - math.exp(-hz[1]) == pytest.approx(at5, abs=0.005)  # beech's two ends a year at 5 % light
        assert 1 - math.exp(-hz[0]) == pytest.approx(0.16, abs=0.005)  # kunstler2005's downy oak
        assert 1 - math.exp(-hz[2]) == pytest.approx(0.157, abs=0.005)  # petritan2007's ash


def test_oak_does_not_fade_to_nothing_in_the_open():
    """Kunstler's oaks die at 9 % a year at 20 % light and 5 % in the open; Petritan's three fade to nought by 15 %."""
    import math
    c, a, s, _ = rates.young_death_measured(["oak"], "high")
    for L, want in ((0.20, 0.09), (0.50, 0.06), (1.0, 0.05)):
        assert 1 - math.exp(-(c[0] + a[0] * math.exp(-(L - rates.SHADE_L5) / s[0]))) == pytest.approx(want, abs=0.01)


def test_measured_runs_and_refuses_an_unknown_beech():
    r = _runner(young_shade="measured", young_beech="low")
    on = dict(zip(r.lib.names, np.asarray(r.params["yd_on"])))
    assert on["oak"] == 1.0 and on["birch"] == 0.0
    with pytest.raises(ValueError, match="young_beech"):
        _runner(young_shade="measured", young_beech="middle")
