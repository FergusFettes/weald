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
def test_forclim_blanket_is_beers_law_on_foliage_area(rep):
    stems, height = 20, 30.0
    for weight in ("dry", "fresh"):
        L, d, area, run = floor_light(rep, stems, height, canopy="forclim", foliage_ka1="max", foliage_weight=weight)
        la = 12.0 * 0.1084 * d**1.7 * (0.35 if weight == "dry" else 1.0)
        assert L == pytest.approx(np.exp(-0.25 * stems * la / area), rel=0.02)


def test_pretzsch_crown_projection():
    L, d, area, _ = floor_light("individuals", 20, 30.0, canopy="pretzsch_l1")
    k = -np.log(0.05) / rates.LAI_CLOSED
    cpa = min(np.exp(0.36) * d**0.98, 400.0)
    assert L == pytest.approx(np.exp(-k * rates.LAI_CROWN * 20 * cpa / area), rel=1e-6)


def test_dynamic_ka1_lies_between_min_and_max():
    lo = floor_light("individuals", 20, 30.0, canopy="forclim", foliage_ka1="max")[0]
    hi = floor_light("individuals", 20, 30.0, canopy="forclim", foliage_ka1="min")[0]
    mid = floor_light("individuals", 20, 30.0, canopy="forclim", foliage_ka1="dynamic")[0]
    assert lo <= mid <= hi


def test_bad_canopy_option_raises():
    with pytest.raises(ValueError):
        runner("bins", SyntheticGround.sites([{}], patches=1), canopy="blanket")
