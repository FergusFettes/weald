"""Small arithmetic checks for the Finnish control replay."""
from runpy import run_path

import numpy as np
import pytest

selection = run_path("experiments/finn_release.py")["selection"]


def test_selection_skips_dead_and_splits_boundary_tree():
    live = np.array([[1., 0.], [1., 1.]])
    end = np.array([[10., 30.], [5., 20.]])
    keep = selection(live, end, 1.25)
    np.testing.assert_array_equal(keep, [[0.25, 0], [0, 1]])
    with pytest.raises(ValueError):
        selection(live, end, 4)
