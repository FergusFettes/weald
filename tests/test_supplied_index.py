"""Under the ForClim index a ground may supply aet_pet_tm[class] without soil-water stores."""

import numpy as np
import pytest

from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround


class IndexOnly:
    def __init__(self, inner):
        self.inner, self.grid, self.classes = inner, inner.grid, inner.classes

    def static(self):
        return self.inner.static()

    def forcing(self, years):
        return {k: v for k, v in self.inner.forcing(years).items() if k not in ("swc_top", "swc_sub", "moisture")}

    def accept(self, year, fields):
        pass


@pytest.mark.parametrize("compact", [False, True])
def test_index_alone_equals_full_ground(compact):
    g = SyntheticGround.landform("catena", n=10)
    a = runner("bins", g, seed_rain=1.0, compact=compact).run(range(30), seed=4)[1]
    b = runner("bins", IndexOnly(g), seed_rain=1.0, compact=compact).run(range(30), seed=4)[1]
    assert a[..., 0].sum() > 0 and np.array_equal(a, b)


def test_other_indices_still_need_the_stores():
    with pytest.raises(ValueError, match="swc_top"):
        runner("bins", IndexOnly(SyntheticGround.landform("flat", n=4)), drought_index="supply_pet")
