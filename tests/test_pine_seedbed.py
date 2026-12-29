import numpy as np
import pytest

from weald.ground.synthetic import pine_seedbed


def test_only_short_and_dry_gain_entry():
    short = np.array([[True, True], [False, False]])
    scale = pine_seedbed(short, short.T, mean=4, background=.25)
    np.testing.assert_array_equal(scale, [[15.25, .25], [.25, .25]])
    assert scale.mean() == 4
    with pytest.raises(ValueError, match="no suitable"):
        pine_seedbed(short, ~short, mean=1, background=.25)
    np.testing.assert_array_equal(pine_seedbed(short, ~short, mean=1, background=1), np.ones_like(scale))


def test_refuse_missing_or_inconsistent_maps():
    dry = np.array([True, False])
    for short in (None, [True], [1., np.nan]):
        with pytest.raises(ValueError, match="boolean"):
            pine_seedbed(short, dry, mean=1, background=.25)
    with pytest.raises(ValueError, match="background"):
        pine_seedbed(dry, dry, mean=1, background=2)
