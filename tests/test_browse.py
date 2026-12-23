import numpy as np

from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround


class Browsed:
    def __init__(self, inner, share):
        self.inner, self.share = inner, share
        self.classes, self.grid, self.yearly = inner.classes, inner.grid, getattr(inner, "yearly", False)

    def static(self):
        return self.inner.static()

    def accept(self, y, f):
        self.inner.accept(y, f)

    def forcing(self, years):
        f = dict(self.inner.forcing(years))
        f["browsed"] = np.broadcast_to(self.share, (len(years),) + self.grid.shape + (len(self.classes), len(self.share))).copy()
        return f


def _stems(share):
    g = SyntheticGround.sites([{}], patches=1)
    run = runner("bins", Browsed(g, share), mortality=())
    st = run.init_state(0)
    st, _ = run.plant(st, "oak", 100.0, 1.0)
    st, _ = run.plant(st, "pine", 100.0, 1.0)
    st, _ = run.plant(st, "yew", 100.0, 15.0)
    _, raw, _ = run.run(range(0, 1), state=st)
    i = [run.model.taxa.index(t) for t in ("oak", "pine", "yew")]
    from weald.core.model import RAW
    return raw[0, ..., RAW.index("stems")].sum(axis=tuple(range(raw.ndim - 3)))[i]


def test_browsing_kills_the_named_share_of_stems_within_reach_only():
    T = 15
    share = np.zeros(T)
    lib_taxa = runner("bins", SyntheticGround.sites([{}])).model.taxa
    share[lib_taxa.index("oak")] = 0.5
    share[lib_taxa.index("yew")] = 0.9
    base, eaten = _stems(np.zeros(T)), _stems(share)
    oak, pine, yew = eaten / base
    np.testing.assert_allclose(oak, 0.5, atol=0.03)
    np.testing.assert_allclose(pine, 1.0, atol=1e-6)
    np.testing.assert_allclose(yew, 1.0, atol=1e-6)  # 15 m: out of reach
