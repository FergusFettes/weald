"""Optional cross-repo test with wold 7ce75db's two-square fixture.

PYTHONPATH=WOLD/tests uv run --with WOLD pytest -p test_finer experiments/check_sun_ground.py
"""

import numpy as np
import pytest
from wold.finer import FineGround

from weald.bench.common import make, recipe, taxa
from weald.run.boxes import REP, boxes


@pytest.mark.parametrize("by,matched,crossed,beech", [("warmth", "runs", "sun", 1.87), ("sun", "sun", "runs", 2.68)])
def test_native_names_on_squares_and_cells(made, by, matched, crossed, beech):
    from test_finer import BOX

    _, squares = made

    def weather(year, *args):
        # Constant synthetic monthly weather, only the name varies.
        return {k: np.full((2, 12), v) for k, v in zip(("tas", "pr", "pet"), (10., 60., 50.), strict=True)}

    weather.base = weather
    weather.evaporation = by
    coarse = squares(False, weather=weather, shore=False)
    for ground in (coarse, FineGround(coarse, "cells", BOX)):
        assert ground.pet_form == matched
        cfg, _ = boxes(young_end="low", seedling_end="hill", bog="thin", drought_slopes=matched, observe="stand")
        run = make(recipe(REP), ground, lib=taxa(), chunk=1, **cfg)
        assert run.params["dl_b"][run.lib.names.index("beech")] == pytest.approx(beech)
        with pytest.raises(ValueError, match="never crossed"):
            make(recipe(REP), ground, lib=taxa(), chunk=1, **(cfg | {"drought_slopes": crossed}))
