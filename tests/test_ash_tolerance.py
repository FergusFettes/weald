"""Ash's tolerance of dieback passed on by seed (#115). ash_inherit = (heritability, starting share or None for today's, share of
pollen from outside, share of seed from outside)."""
from statistics import NormalDist

import numpy as np
import pytest

from weald.bench.common import runner, taxa
from weald.core.model import RAW, Config
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.run.boxes import BOXES

SEEDLINGS = {k: v for k, v in BOXES.items() if k.startswith(("seedling_", "establishment", "entry_", "count_once"))}
NORM = NormalDist()
ENDS = [(0.0, 0.0), (1.0, 0.2)]


def _runner(g, end, **more):
    kw = dict(seed_rain=0.0, disturbance_interval=None, dispersal="two_dt", support_m=300.0, edges="wrapped", patch_m2=900.0, slots=1024,
              young_end="high", seedling_end="lowland", disease=end, mortality=(*Config().mortality, "ash_dieback"))
    return runner("individuals", g, lib=taxa(["ash", "oak"]), **(SEEDLINGS | kw | more))


def _ash(end, years=(0, 40), state=None, **more):
    """Ash and oak by seed alone, with the seedling stage, from planted trees that already bear; ash dieback on from year 0."""
    r = _runner(SyntheticGround.sites([{}] * 3, patches=3, cell_m=100.0), end, **more)
    if state is None:
        state = r.init_state(0)
        for kind in ("ash", "oak"):
            state, _ = r.plant(state, kind, 12 * (np.asarray(state["frac"]) > 0), 15.0, dbh=25.0, seed=2, year=0)
    return r.run(range(*years), state=state, seed=2)


def _same(a, b):
    assert np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2])
    for k in a[0]:
        assert np.array_equal(a[0][k], b[0][k]), k
    assert not {"ash_a", "_ash"} & set(a[0])


@pytest.mark.parametrize("end", ["low", "high"])
def test_the_wood_it_is_judged_on_has_young_ash_and_deaths(end):
    st, raw, _ = _ash(end)
    new = np.asarray(raw)[..., 0, RAW.index("recruits")].sum()
    dead = np.asarray(raw)[..., 0, RAW.index("disease")].sum()
    assert new > 100 and dead > 50 and np.asarray(st["sdl"])[..., 0, :].sum() > 0


def test_another_share_spared_shows(monkeypatch):
    a = _ash("high")
    monkeypatch.setitem(rates.ASH_TOLERANT, "high", 0.06)
    b = _ash("high")
    assert not np.array_equal(a[1], b[1])


@pytest.mark.parametrize("pollen,seed", ENDS)
@pytest.mark.parametrize("end", ["low", "high"])
def test_heritability_nought_is_todays_wood_to_the_bit(end, pollen, seed):
    _same(_ash(end), _ash(end, ash_inherit=(0.0, None, pollen, seed)))


def test_heritability_nought_is_todays_wood_packed_or_not_and_resumed():
    on = (0.0, None, 1.0, 0.2)
    today = _ash("high")
    _same(_ash("high", compact=False), _ash("high", compact=False, ash_inherit=on))
    half = _ash("high", years=(0, 17), ash_inherit=on)[0]
    rest = _ash("high", years=(17, 40), state=half, ash_inherit=on)[0]
    for k in today[0]:
        assert np.array_equal(today[0][k], rest[k]), k


def _share(mean, var, h2, spared):
    return np.vectorize(NORM.cdf)((mean + NORM.inv_cdf(spared)) / np.sqrt(var + 1 - h2))


def _hand(spared, h2, pollen=0.0, seed=0.0):
    """Share spared among the young of spared parents, by the threshold model on paper."""
    i = NORM.pdf(NORM.inv_cdf(spared)) / spared  # mean score of the spared, in standard deviations
    own = 1 - h2 * i * (i + NORM.inv_cdf(spared))  # what choosing them leaves of the variance of a, over h2
    home = _share(h2 * i, h2 * own / 2 + h2 / 2, h2, spared)
    out = _share(h2 * i / 2, h2 * (own + 1) / 4 + h2 / 2, h2, spared)
    return (1 - seed) * ((1 - pollen) * home + pollen * out) + seed * spared


@pytest.mark.parametrize("spared,h2,pollen,seed", [(0.03, 0.45, 0.0, 0.0), (0.03, 0.45, 1.0, 0.0), (0.03, 0.2, 0.7, 0.2), (0.40, 0.45, 0.0, 0.0)])
def test_pools_and_draws_meet_the_hand_sum(spared, h2, pollen, seed):
    g = np.random.default_rng(1)
    a = g.normal(0, h2**0.5, 2_000_000)
    a = a[g.uniform(size=a.size) < np.asarray(rates.spared_line(a, h2, spared))]
    s = np.array([a.size, a.sum(), (a * a).sum()])
    pools = rates.ash_seed_pools(np.array(1.0), s, s, np.array(0.0), h2, pollen, seed)
    young = rates.ash_from_pools(pools, g.uniform(size=400_000), g.normal(size=400_000))
    assert np.asarray(rates.spared_line(young, h2, spared)).mean() == pytest.approx(_hand(spared, h2, pollen, seed), abs=0.004)


@pytest.mark.parametrize("pollen,seed", [(0.0, 0.0), (1.0, 0.0), (0.0, 0.2)])
def test_one_generation_in_the_wood_meets_the_hand_sum(pollen, seed):
    """Only spared ash stand, and 24 years are too few for their young to bear: waiting seedlings and the newest trees are one generation."""
    h2, spared, one = 0.45, 0.03, (0.45, 0.03, pollen, seed)
    grid = SyntheticGround.sites([{}] * 400, patches=3, cell_m=100.0)
    r = _runner(grid, "high", ash_inherit=one, slots=256)
    st = r.init_state(0)
    st, _ = r.plant(st, "ash", 24 * (np.asarray(st["frac"]) > 0), 15.0, dbh=25.0, seed=2, year=0)
    keep = np.asarray(st["tol"]) < np.asarray(rates.spared_line(np.asarray(st["ash_a"]), h2, spared))
    parents = np.asarray(st["ash_a"])[keep & (np.asarray(st["n"]) > 0)]
    assert len(parents) > 500
    st = st | {"n": st["n"] * keep}
    before = r.run(range(0, 23), state=st, seed=2)[0]
    st = r.run(range(23, 24), state=before, seed=2)[0]
    pools = np.asarray(st["ash_young"]).astype(float)
    n, m, q = (pools[..., i::3, :].sum(tuple(range(pools.ndim - 2)) + (-1,)) for i in range(3))
    assert n.sum() == pytest.approx(np.asarray(st["sdl"])[..., 0, :].sum(), rel=1e-4)  # the pools are the ash seedlings
    on = n > 0
    waiting = (n[on] * _share(m[on] / n[on], q[on] / n[on] - (m[on] / n[on]) ** 2, h2, spared)).sum() / n.sum()
    assert waiting == pytest.approx(_hand(*one[1::-1], pollen, seed), abs=0.02)
    new = (np.asarray(st["n"]) > 0) & (np.asarray(st["tol"]) != np.asarray(before["tol"])) & (np.asarray(st["tx"]) == 0)
    assert new.sum() > 500
    assert np.asarray(rates.spared_line(np.asarray(st["ash_a"])[new], h2, spared)).mean() == pytest.approx(waiting, abs=0.02)


def test_inheritance_shows_and_does_not_hang_on_packing_or_a_pause():
    on = (0.45, 0.03, 0.7, 0.2)
    a, b = _ash("high", ash_inherit=on), _ash("high", ash_inherit=on, compact=False)
    stands = np.asarray(a[0]["n"]) > 0
    assert np.array_equal(a[0]["n"], b[0]["n"])
    for k in ("tx", "tol", "ash_a"):
        assert np.allclose(np.asarray(a[0][k])[stands], np.asarray(b[0][k])[stands], atol=1e-4), k
    rest = _ash("high", years=(17, 40), state=_ash("high", years=(0, 17), ash_inherit=on)[0], ash_inherit=on)
    for k in a[0]:
        assert np.array_equal(a[0][k], rest[0][k]), k
    assert not np.array_equal(a[1], _ash("high", ash_inherit=(0.0, 0.03, 0.7, 0.2))[1])


def test_what_cannot_be_inherited_is_refused():
    for bad in ((1.0, None, 0.0, 0.0), (0.4, 1.0, 0.0, 0.0), (0.4, None, 1.2, 0.0)):
        with pytest.raises(ValueError, match="heritability under 1"):
            _ash("high", ash_inherit=bad)
    with pytest.raises(ValueError, match="needs ash and mortality"):
        _ash(None, ash_inherit=(0.4, None, 0.0, 0.0), mortality=Config().mortality)
    with pytest.raises(ValueError, match="resprout"):
        _ash("high", ash_inherit=(0.4, None, 0.0, 0.0), resprout="stump")
