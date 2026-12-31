"""Ash's tolerance of dieback passed on by seed (#115). ash_inherit = (heritability, starting share or None for today's, share of
pollen from outside, share of seed from outside, what those carry: "start" | "wood")."""
import numpy as np
import pytest

from weald.bench.common import runner, taxa
from weald.core.model import RAW, Config
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.run.boxes import BOXES

SEEDLINGS = {k: v for k, v in BOXES.items() if k.startswith(("seedling_", "establishment", "entry_", "count_once"))}
ENDS = [(0.0, 0.0), (1.0, 0.2)]


def _ash(end, compact=True, years=(0, 40), state=None, **more):
    """Ash and oak by seed alone, with the seedling stage, from planted trees that already bear; ash dieback on from year 0."""
    g = SyntheticGround.sites([{}] * 3, patches=3, cell_m=100.0)
    kw = dict(seed_rain=0.0, disturbance_interval=None, dispersal="two_dt", support_m=300.0, edges="wrapped", patch_m2=900.0, slots=1024,
              young_end="high", seedling_end="lowland", compact=compact, disease=end, mortality=(*Config().mortality, "ash_dieback"))
    r = runner("individuals", g, lib=taxa(["ash", "oak"]), **(SEEDLINGS | kw | more))
    if state is None:
        state = r.init_state(0)
        for kind in ("ash", "oak"):
            state, _ = r.plant(state, kind, 12 * (np.asarray(state["frac"]) > 0), 15.0, dbh=25.0, seed=2, year=0)
    return r.run(range(*years), state=state, seed=2)


def _same(a, b):
    assert np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2])
    for k in a[0]:
        assert np.array_equal(a[0][k], b[0][k]), k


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


not_yet = pytest.mark.xfail(raises=TypeError, strict=True, reason="ash_inherit waits for the geneticist's word (#115)")


@not_yet
@pytest.mark.parametrize("carries", ["start", "wood"])
@pytest.mark.parametrize("pollen,seed", ENDS)
@pytest.mark.parametrize("end", ["low", "high"])
def test_heritability_nought_is_todays_wood_to_the_bit(end, pollen, seed, carries):
    _same(_ash(end), _ash(end, ash_inherit=(0.0, None, pollen, seed, carries)))


@not_yet
def test_heritability_nought_is_todays_wood_packed_or_not_and_resumed():
    on = (0.0, None, 1.0, 0.2, "start")
    today = _ash("high")
    _same(_ash("high", compact=False), _ash("high", compact=False, ash_inherit=on))
    half = _ash("high", years=(0, 17), ash_inherit=on)[0]
    rest = _ash("high", years=(17, 40), state=half, ash_inherit=on)[0]
    for k in today[0]:
        assert np.array_equal(today[0][k], rest[k]), k
