import jax.numpy as jnp
import numpy as np
import pytest

from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates


def floor_light(rep, n_stems, height, **cfg):
    run = runner(rep, SyntheticGround.sites([{}], patches=1), disturbance_interval=None, **cfg)
    st = run.init_state(0)
    frac = np.asarray(st["frac"]).reshape(-1)
    c = int(frac.argmax())
    stems = np.zeros(frac.size)
    stems[c] = n_stems
    st, _ = run.plant(st, "beech", stems.reshape((1, 1, -1)), height)
    m = run.model
    h, n, pe, _ = m._elements(st, m.live(run.params))
    area = st["frac"] * m.cell_area
    tau = m._tau(st, h, n, pe, area)
    d = float(jnp.where(n > 0, rates.stem_dbh(h, pe), 0.0).max())
    return float(jnp.exp(-tau.sum(-1)).reshape(-1)[c]), d, float(np.asarray(area).reshape(-1)[c]), run


@pytest.mark.parametrize("rep", ["individuals", "bins"])
def test_forclim1994_is_beers_law_on_double_sided_foliage_area(rep):
    """Bugmann 1994 eqs. 3.20-3.21: area = kC2 kA1 D^kA2 with beech's group curve (0.06, 1.70), kC2 12."""
    stems, height = 20, 30.0
    L, d, area, run = floor_light(rep, stems, height, canopy="forclim1994")
    la = 12.0 * 0.06 * d**1.7
    assert L == pytest.approx(np.exp(-0.25 * stems * la / area), rel=0.02)


def test_forclim2009_foliage_lies_between_its_envelopes():
    stems, height = 20, 30.0
    L, d, area, run = floor_light("individuals", stems, height, canopy="forclim2009")
    full = np.exp(-0.25 * stems * 12.0 * 0.1084 * d**1.7 / area)
    assert full <= L


def test_pretzsch_crown_projection():
    L, d, area, _ = floor_light("individuals", 20, 30.0, canopy="pretzsch_l1")
    k = -np.log(0.05) / rates.LAI_CLOSED
    cpa = min(np.exp(0.36) * d**0.98, 400.0)
    assert L == pytest.approx(np.exp(-k * rates.LAI_CROWN * 20 * cpa / area), rel=1e-6)


def test_bad_canopy_option_raises():
    with pytest.raises(ValueError):
        runner("bins", SyntheticGround.sites([{}], patches=1), canopy="blanket")


def test_forclim94_light_curves_meet_their_compensation_points():
    assert float(rates.light_response_94(jnp.asarray(0.05), 1.0)) == pytest.approx(0.0, abs=1e-12)
    assert float(rates.light_response_94(jnp.asarray(0.08), 9.0)) == pytest.approx(0.0, abs=1e-12)
    assert float(rates.light_response_94(jnp.asarray(1.0), 9.0)) > 1.0  # uncapped, as printed


def test_forclim94_recruits_need_the_kly_threshold():
    p = {"kly94": jnp.asarray([3.0, 7.0])}
    r = rates.forclim94_recruits(jnp.asarray(0.1), 1.0, p)
    assert float(r[0]) == pytest.approx(0.1 * 3 / 833.3) and float(r[1]) == 0.0
