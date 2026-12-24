import numpy as np

from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround


def test_seed_from_outside_grows_trees_only_where_it_falls():
    g = SyntheticGround.landform("flat", n=4, cell_m=100.0)
    read = g.forcing

    def forcing(years):
        f = read(years)
        s = np.zeros((len(years),) + g.grid.shape + (15,))
        s[:, 0, 0, :] = 1.0
        return f | {"seed_in": s}

    g.forcing = forcing
    for hold in (False, True):
        r = runner("bins", g, seed_rain=0.0)
        r.hold = hold
        _, raw, _ = r.run(range(0, 40))
        ba = raw[-1][..., 1].sum((-1, -2))
        assert ba[0, 0] > 0 and ba.sum() == ba[0, 0]
