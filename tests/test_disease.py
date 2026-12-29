import numpy as np
import pytest

from weald.bench.common import boxes_runner, runner, taxa
from weald.core.model import RAW, Config
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.run.boxes import HASH, boxes

PAIR = rates.DISEASES
QUIET = dict(seed_rain=0.0, disturbance_interval=None, dispersal="none")


def _wood(kind, dbh, mortality, years, end="high", stems=300, rep="individuals"):
    """Stems of one size and kind on eight stands, dying of the named diseases alone: (living, dead of disease) at the end."""
    g = SyntheticGround.sites([{}] * 8, patches=1, cell_m=30.0)
    r = runner(rep, g, lib=taxa([kind, "oak"]), mortality=mortality, disease=end if mortality else None, **QUIET)
    st, added = r.plant(r.init_state(0), kind, stems * (np.asarray(r.init_state(0)["frac"]) > 0), 12.0, dbh=dbh, seed=3, year=0)
    st, raw, _ = r.run(range(years), state=st, seed=3)
    t = r.lib.names.index(kind)
    return float(np.asarray(added)[..., t].sum()), float(np.asarray(st["n"]).sum()), float(np.asarray(raw)[..., t, RAW.index("disease")].sum())


@pytest.mark.parametrize("end", ["low", "high"])
def test_elms_die_at_the_counted_rate_and_small_ones_do_not(end):
    n0, n, dead = _wood("elm", 30.0, ("elm_disease",), 3, end)
    want = 1 - (1 - rates.ELM_DISEASE[end]) ** 3
    assert dead == pytest.approx(n0 - n)
    assert abs(dead / n0 - want) < 4 * (want * (1 - want) / n0) ** 0.5
    assert _wood("elm", 5.0, ("elm_disease",), 1, end)[2] == 0
    assert _wood("oak", 30.0, PAIR, 1, end)[2] == 0


@pytest.mark.parametrize("end,dbh,cls", [("low", 15.0, 1), ("high", 15.0, 1), ("low", 40.0, 2), ("high", 40.0, 2)])
def test_ash_dies_at_the_counted_rate_in_its_first_year(end, dbh, cls):
    n0, n, dead = _wood("ash", dbh, ("ash_dieback",), 1, end)
    want = rates.ASH_DIEBACK[end][cls]
    assert dead == pytest.approx(n0 - n) and abs(dead / n0 - want) < 4 * (want * (1 - want) / n0) ** 0.5


def test_the_same_tolerant_ash_live_on():
    n0, n, _ = _wood("ash", 15.0, ("ash_dieback",), 250)
    assert 0.03 < n / n0 < 0.075  # ASH_TOLERANT high 0.05
    assert _wood("ash", 15.0, ("ash_dieback",), 300)[1] == pytest.approx(n, rel=0.05)


def test_british_counts_of_ash_lie_between_the_ends():
    kent = [(697, 0), (760, 6), (726, 16), (362, 28), (705, 4), (474, 61), (932, 43), (171, 3), (96, 0)]  # coker2019 table 1, five years
    n, d = np.array(kent).sum(0)
    yearly = [1 - (1 - x) ** 0.2 for x in (d / n, 28 / 141)]
    assert rates.ASH_DIEBACK["low"][2] < yearly[0] < yearly[1] < rates.ASH_DIEBACK["high"][1]


def test_young_trees_draw_and_keep_their_tolerance():
    g = SyntheticGround.sites([{}, {}], patches=2, cell_m=30.0)
    r = runner("individuals", g, lib=taxa(["ash", "elm"]), seed_rain=50.0, disease="low",
               mortality=(*Config().mortality, *PAIR))
    a = r.run(range(20), seed=1)[0]
    b = r.run(range(20, 21), state=a, seed=1)[0]
    n, u = np.asarray(a["n"]), np.asarray(a["tol"])
    assert (n > 0).sum() > 50 and 0.3 < u[n > 0].mean() < 0.95
    old = (n > 0) & (np.asarray(b["n"]) > 0) & (np.asarray(b["h"]) > 2.0) & (np.asarray(a["h"]) > 2.0)
    assert old.any() and np.array_equal(u[old], np.asarray(b["tol"])[old])


def test_the_switch_must_be_whole():
    for kw in (dict(disease="low"), dict(mortality=PAIR), dict(disease="some", mortality=PAIR)):
        with pytest.raises(ValueError):
            runner("individuals", SyntheticGround.sites([{}]), **kw)
    with pytest.raises(ValueError, match="single trees"):
        runner("bins", SyntheticGround.sites([{}]), disease="low", mortality=PAIR)


def test_boxes_leave_it_off_for_the_past_and_name_it_for_today():
    ends = dict(young_end="low", seedling_end="hill", bog="none", drought_slopes="thornthwaite")
    past, name = boxes(**ends)
    assert "disease" not in past and "disease" not in name and not set(PAIR) & set(past["mortality"])
    now, name = boxes(**ends, disease="high")
    assert now["mortality"] == (*past["mortality"], *PAIR) and "disease=high" in name and HASH in name
    with pytest.raises(ValueError):
        boxes_runner(SyntheticGround.sites([{}]), **ends, disease="some")


def test_a_wood_grown_before_the_disease_is_given_its_draws():
    g = SyntheticGround.sites([{}] * 4, patches=1, cell_m=30.0)
    kw = dict(lib=taxa(["ash", "oak"]), **QUIET)
    before = runner("individuals", g, mortality=(), **kw)
    st, _ = before.plant(before.init_state(0), "ash", 300 * (np.asarray(before.init_state(0)["frac"]) > 0), 12.0, dbh=15.0, seed=3, year=0)
    now = runner("individuals", g, mortality=("ash_dieback",), disease="high", **kw)
    with pytest.raises(ValueError, match="draw_tolerance"):
        now.run(range(1), state=st, seed=3)
    st = now.model.draw_tolerance(st, now.gcell, 3, 0)
    left = float(np.asarray(now.run(range(150), state=st, seed=3)[0]["n"]).sum())
    assert 0.02 < left / float(np.asarray(st["n"]).sum()) < 0.09
