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
