import jax.numpy as jnp
import numpy as np
import pytest

from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.taxa.library import load

KINDS = ["oak", "beech", "pine", "birch", "alder"]


def _r(**kw):
    kw = dict(drought_form="line", drought_end="hard", drought_slopes="runs") | kw
    return runner("bins", SyntheticGround.sites([{}], patches=1, pet_form="runs"), lib=load("british15").subset(KINDS), **kw)


def _drv(r, s, h=20.0):
    p = r.model.live(r.params)
    T = len(KINDS)
    env = {"t_cold": jnp.full(T, 2.0), "t_warm": jnp.full(T, 16.0), "gdd5": jnp.full(T, 2000.0), "moisture": jnp.full(T, 1.0 - s),
           "wetness": jnp.zeros(T), "drought_line": r.model.cfg.drought_form == "line", "drought_line_entry": r.model.cfg.drought_entry == "line"}
    return rates.degree_day_drought(env, p), p


@pytest.mark.parametrize("light", [1.0, 0.6])  # 0.6: over birch's compensation
def test_a_grown_tree_loses_what_the_rings_lost_at_full_and_poor_light(light):
    r = _r()
    b = np.asarray(r.params["dl_b"])
    g = {}
    for s in (0.0, 0.3):
        d, p = _drv(r, s)
        g[s] = np.asarray(rates.optimum_times_reduction(jnp.full(len(KINDS), 3.0), jnp.full(len(KINDS), light), d, p, "square_root")[0])
    assert g[0.3] / g[0.0] == pytest.approx(1 - 0.3 * b, abs=1e-6)
    assert b.tolist() == [1.01, 1.87, 1.21, 1.87, 1.87]


def test_entry_takes_the_line_itself_or_todays_door_and_alder_may_keep_its_limit():
    r = _r(drought_end="kind", drought_keep=("alder",))
    d, _ = _drv(r, 0.3)
    b = np.asarray(r.params["dl_b"])
    est = np.asarray(d["est_ok"])
    assert est[:4] == pytest.approx(1 - 0.3 * b[:4])
    door, _ = _drv(r, 0.3)
    today = _r(drought_form="gate", drought_end=None, drought_slopes=None)
    t, _ = _drv(today, 0.3)
    assert est[4] == float(np.asarray(t["est_ok"])[4]) and float(np.asarray(d["f_drought"])[4]) == pytest.approx(float(np.asarray(t["f_drought"])[4]))
    door_r = _r(drought_entry="door")
    dd, _ = _drv(door_r, 0.3)
    assert np.array_equal(np.asarray(dd["est_ok"]), np.asarray(t["est_ok"]))


def test_birch_at_nought_arm_and_refusals():
    r = _r(drought_b=(("birch", 0.0),))
    assert float(r.params["dl_b"][KINDS.index("birch")]) == 0.0
    with pytest.raises(ValueError, match="square-root"):
        _r(combine="cube_root")
    with pytest.raises(ValueError, match="kind | hard"):
        _r(drought_end=None)
    with pytest.raises(ValueError, match="drought_young"):
        _r(drought_young=0.1)
    with pytest.raises(ValueError, match="belong to drought_form line"):
        _r(drought_form="gate")


def test_dry_years_kill_young_stems_only_up_to_the_end_and_slow_growth_on_a_run():
    r = _r(drought_young=0.1, mortality=("background_max_age", "slow_growth_forclim", "drought_young"))
    for s, want in ((0.08, 0.0), (0.05, 0.0), (0.175, 0.05), (0.27, 0.1)):
        assert np.asarray(_drv(r, s)[0]["young_dry"]) == pytest.approx(want), s
    d, p = _drv(r, 0.54)
    hz = rates.drought_young(jnp.ones(5), {"young_dry": d["young_dry"], "dbh": jnp.asarray([1.0, 1.0, 1.0, 1.0, 20.0])}, p)
    assert np.asarray(hz)[:4] == pytest.approx(-np.log1p(-0.1)) and float(hz[4]) == 0.0


def test_a_line_run_names_its_index_and_never_crosses_it():
    from weald.processes import rates
    with pytest.raises(ValueError, match="drought_slopes"):
        _r(drought_slopes=None)
    assert rates.drought_line_b(["beech", "elm"], "hard", "runs").tolist() == [1.87, 1.87]
    assert rates.drought_line_b(["beech", "elm"], "hard", "thornthwaite").tolist() == [2.35, 2.35]
    assert rates.drought_line_b(["oak", "beech", "pine", "elm"], "hard", "sun").tolist() == [1.23, 2.68, 1.48, 2.68]
    assert rates.drought_line_b(["oak", "beech", "pine", "elm"], "kind", "sun").tolist() == [0.33, 1.04, 0.79, 0.33]
    from weald.ground.tiles import TileGround
    from weald.ground.landsim import LandsimGround
    assert TileGround.pet_form == "runs" and LandsimGround.pet_form == "landsim"


def test_a_ground_on_another_evaporation_is_refused():
    from weald.ground.parts import PartedGround
    kw = dict(lib=load("british15").subset(KINDS), drought_form="line", drought_end="hard", drought_slopes="runs")
    for g in (SyntheticGround.sites([{}], patches=1), PartedGround(SyntheticGround.sites([{}], patches=1), 2),
              SyntheticGround.sites([{}], patches=1, pet_form="sun")):  # its own Thornthwaite or sun
        with pytest.raises(ValueError, match="never crossed"):
            runner("bins", g, **kw)
    kw_sun = kw | {"drought_slopes": "sun"}
    for g in (SyntheticGround.sites([{}], patches=1), SyntheticGround.sites([{}], patches=1, pet_form="runs")):
        with pytest.raises(ValueError, match="never crossed"):
            runner("bins", g, **kw_sun)
    nameless = type("G", (), {k: getattr(SyntheticGround.sites([{}], patches=1), k) for k in ("grid", "classes", "static", "forcing", "accept")})()
    with pytest.raises(ValueError, match="never crossed"):
        runner("bins", nameless, **kw)
    with pytest.raises(ValueError, match="never crossed"):
        runner("bins", nameless, **kw_sun)
    split = PartedGround(SyntheticGround.sites([{}], patches=1, pet_form="runs"), 2)
    assert split.pet_form == "runs"
    runner("bins", split, **kw)
    split_sun = PartedGround(SyntheticGround.sites([{}], patches=1, pet_form="sun"), 2)
    assert split_sun.pet_form == "sun"
    runner("bins", split_sun, **kw_sun)
