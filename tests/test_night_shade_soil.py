"""The night's knock-outs touch the west half, or the bog, and nothing else."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import night_shade_soil as night


def block():
    sf = np.zeros((10, 10, 3), np.float32)
    sf[..., 1] = 1.0
    sf[:, 9] = [0.0, 0.0, 1.0]
    return {
        "site_fraction": sf,
        "aet_pet_tm": np.full(sf.shape, 0.9),
        "base_status": np.full(sf.shape, 0.5),
        "gyc_share": np.ones(sf.shape[:-1]),
    }


@pytest.mark.parametrize(
    "kind, field, west, east",
    [("dry", "aet_pet_tm", 0.54, 0.9), ("sour", "base_status", 0.1, 0.5), ("base", "base_status", 1.0, 0.35), ("hungry", "n_avail", 30.0, 100.0)],
)
def test_west_half_alone(kind, field, west, east):
    was = block()
    out = night.altered(was, kind)
    assert np.allclose(out[field][:, :5], west)
    assert np.allclose(out[field][:, 5:], east)
    for k in set(was) - {field}:
        assert np.array_equal(out[k], was[k])


def test_short_goes_by_bog():
    out = night.altered(block(), "short")
    assert np.allclose(out["gyc_share"][:, 9], 0.1)
    assert np.allclose(out["gyc_share"][:, :9], 1.0)


def test_unknown_kind():
    with pytest.raises(ValueError):
        night.altered(block(), "wet")
