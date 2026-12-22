import numpy as np
import pytest

from weald.bench.common import SEED_RAIN, runner, taxa
from weald.ground.synthetic import SyntheticGround
from weald.run.runner import RAW


def _recruits(establishment, rain, **kw):
    run = runner("individuals", SyntheticGround.sites([{}], patches=4), lib=taxa(["pine", "beech"]), seed_rain=rain,
                 establishment=establishment, observe="domain", **kw)
    _, raw, _ = run.run(range(20), seed=3)
    return np.asarray(raw[..., RAW.index("recruits")])


def test_seeded_entry_is_forclim_when_seed_is_plentiful():
    assert np.array_equal(_recruits("forclim1994_seeded", SEED_RAIN), _recruits("forclim1994", SEED_RAIN))


def test_seeded_entry_needs_seed():
    assert _recruits("forclim1994_seeded", 0.0).sum() == 0
    assert _recruits("forclim1994", 0.0).sum() > 0
    assert 0 < _recruits("forclim1994_seeded", 1.0).sum() < _recruits("forclim1994", 1.0).sum()


@pytest.mark.parametrize("establishment", ["weald", "forclim1994", "forclim1994_seeded"])
def test_est_cap_zero_shuts_entry(establishment):
    assert _recruits(establishment, SEED_RAIN, est_cap=0.0).sum() == 0
