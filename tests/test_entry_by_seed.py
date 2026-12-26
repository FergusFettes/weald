import numpy as np
import pytest

from weald.bench.common import runner, taxa
from weald.ground.synthetic import SyntheticGround
from weald.run.runner import RAW


def _recruits(rain, **kw):
    run = runner("bins", SyntheticGround.sites([{}], patches=1), lib=taxa(["pine", "birch"]), seed_rain=rain, number="expected",
                 establishment="counted_young", entry_cap="none", disturbance="none", observe="domain", **kw)
    _, raw, _ = run.run(range(3), seed=3)
    return np.asarray(raw[..., RAW.index("recruits")])[0].sum(axis=tuple(range(np.asarray(raw).ndim - 2)))


def test_entry_by_seed_follows_seed_with_no_cap():
    lo, hi = _recruits(1.0, young_end="low"), _recruits(1000.0, young_end="low")
    assert np.allclose(hi, 1000 * lo, rtol=1e-4) and (lo > 0).all()


def test_young_end_high_over_low():
    assert (_recruits(10.0, young_end="high") > _recruits(10.0, young_end="low")).all()


def test_count_once_needs_entry_cap_kin():
    with pytest.raises(ValueError):
        runner("bins", SyntheticGround.sites([{}], patches=1), lib=taxa(["pine"]), count_once=True)
