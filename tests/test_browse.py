import numpy as np

from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround


class Browsed:
    def __init__(self, inner, share, lost=None, reach=None):
        self.inner, self.share, self.lost, self.reach = inner, share, lost, reach
        self.classes, self.grid, self.yearly = inner.classes, inner.grid, getattr(inner, "yearly", False)

    def static(self):
        return self.inner.static()

    def accept(self, y, f):
        self.inner.accept(y, f)

    def forcing(self, years):
        f = dict(self.inner.forcing(years))
        shape = (len(years),) + self.grid.shape + (len(self.classes), len(self.share))
        f["browsed"] = np.broadcast_to(self.share, shape).copy()
        if self.lost is not None:
            f["browse_lost"] = np.broadcast_to(self.lost, shape).copy()
        if self.reach is not None:
            f["browse_h"] = np.full(shape[:-1], self.reach)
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


def _grown(lost, reach=None):
    """Mean oak height after the first year (planted stems settle onto their class) and the second."""
    g = SyntheticGround.sites([{}], patches=1)
    run = runner("bins", Browsed(g, np.zeros(15), lost, reach), mortality=())
    st = run.init_state(0)
    st, _ = run.plant(st, "oak", 100.0, 1.0)
    i, out = run.model.taxa.index("oak"), []
    for y in range(2):
        st, _, _ = run.run(range(y, y + 1), state=st)
        h, n, _, _ = run.model._elements(st, run.params)
        h, n = np.asarray(h)[..., i, :], np.asarray(n)[..., i, :]
        out.append((h * n).sum() / n.sum())
    return out[1] - out[0]


def test_browsing_takes_the_named_share_of_growth_within_the_reach_sent():
    lost = np.zeros(15)
    lost[runner("bins", SyntheticGround.sites([{}])).model.taxa.index("oak")] = 1.0
    free, held, above = _grown(np.zeros(15)), _grown(lost), _grown(lost, reach=0.5)
    assert free > 0.1
    assert abs(held) < 0.1 * free  # all growth eaten; the class flux scheme spreads a little
    np.testing.assert_allclose(above, free, rtol=1e-6)  # stems above a 0.5 m reach
