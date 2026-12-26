import numpy as np
import pytest

from weald.bench.common import runner
from weald.core.model import RAW
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.taxa.library import load


class _Bitten:
    """A ground adding seedling bites by stand and kind."""

    def __init__(self, share, T):
        self.g, self.share, self.T = SyntheticGround.sites([{}] * 2, patches=2), share, T
        self.grid, self.classes, self.static, self.pet_form = self.g.grid, self.g.classes, self.g.static, "runs"

    def forcing(self, years):
        f = dict(self.g.forcing(years))
        sh = np.shape(f["t_cold"]) + (len(self.classes), self.T, len(rates.SEEDLING_EDGES) - 1)  # by stand, kind and seedling class
        return f | {"seedling_bitten": np.full(sh, self.share), "seedling_killed": np.zeros(sh)}

    def accept(self, *a):
        pass


@pytest.mark.parametrize("rep,kw", [("bins", dict(n_bins=10, bin_move="mean")), ("individuals", dict(slots=256))])
def test_seedling_bites_slow_the_seedlings_in_bins_and_single_trees(rep, kw):
    lib = load("british15").subset(["pine", "birch", "oak"])
    rec = []
    for share in (0.0, 0.5):
        r = runner(rep, _Bitten(share, len(lib.names)), lib=lib, seed_rain=20.0, disturbance="none", seedling_stage=True, **kw)
        rec.append(float(np.asarray(r.run(range(30), seed=1)[1])[..., RAW.index("recruits")].sum()))
    assert rec[0] > 0 and rec[1] < rec[0]
