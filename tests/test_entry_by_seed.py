import numpy as np
import pytest

from weald.bench.common import runner, taxa
from weald.ground.synthetic import SyntheticGround
from weald.run.runner import RAW


def _recruits(rain, **kw):
    run = runner("bins", SyntheticGround.sites([{}], patches=1), lib=taxa(["pine", "birch"]), seed_rain=rain, number="expected",
                 establishment="counted_young", entry_cap="none", disturbance="none", observe="domain", **kw)
    _, raw, _ = run.run(range(3), seed=3)
    return np.asarray(raw[..., RAW.index("recruits")])[0].sum(axis=tuple(range(np.asarray(raw).ndim - 2)))


def test_entry_by_seed_follows_seed_with_no_cap():
    lo, hi = _recruits(1.0, young_end="low"), _recruits(1000.0, young_end="low")
    assert np.allclose(hi, 1000 * lo, rtol=1e-4) and (lo > 0).all()


def test_young_end_high_over_low():
    assert (_recruits(10.0, young_end="high") > _recruits(10.0, young_end="low")).all()


def test_count_once_needs_entry_cap_kin():
    with pytest.raises(ValueError):
        runner("bins", SyntheticGround.sites([{}], patches=1), lib=taxa(["pine"]), count_once=True)
    with pytest.raises(ValueError):
        runner("bins", SyntheticGround.sites([{}], patches=1), lib=taxa(["pine"]),
               establishment="counted_young", count_once="bogus")
    with pytest.raises(ValueError):
        runner("bins", SyntheticGround.sites([{}], patches=1), lib=taxa(["pine"]),
               establishment="counted_young", count_once=1)
    with pytest.raises(ValueError, match="seedling_stage"):
        runner("bins", SyntheticGround.sites([{}], patches=1), lib=taxa(["pine"]),
               establishment="counted_young", count_once="extra")


def _open_run(count_once, bitten=0.0, seedling_end="lowland", seedling_pace=None, site=None, years=25):
    from weald.processes import rates

    g = SyntheticGround.sites([site or {"t_mean": 10.0, "t_amp": 6.5, "precip": 1200.0}], patches=1, cell_m=100.0)
    S = len(rates.SEEDLING_EDGES) - 1
    lib = taxa(["pine", "birch"])

    def forcing(yrs, read=g.forcing):
        f = dict(read(yrs))
        f = {k: np.ascontiguousarray(np.asarray(v)[:, :, :, [1]]) if np.ndim(v) >= 4 and np.shape(v)[3] == len(g.classes) else v
             for k, v in f.items()}
        sh = np.shape(f["t_cold"])
        f["site_fraction"] = np.ones(sh + (1,))
        if bitten > 0:
            f["seedling_bitten"] = np.full(sh + (1, len(lib.names), S), bitten)
            f["seedling_killed"] = np.zeros(sh + (1, len(lib.names), S))
        return f

    g2 = type("G", (), {"pet_form": g.pet_form, "grid": g.grid, "classes": (g.classes[1],), "static": g.static,
                        "forcing": staticmethod(forcing), "accept": staticmethod(lambda *a: None)})()
    r = runner("bins", g2, lib=lib, seed_rain=1e-4, number="expected", establishment="counted_young",
               entry_cap="none", young_end="low", count_once=count_once, disturbance="none",
               seedling_stage=True, seedling_end=seedling_end, seedling_pace=seedling_pace, observe="domain")
    st, raw, _ = r.run(range(years), seed=1)
    rec = np.asarray(raw[..., RAW.index("recruits")]).sum(axis=0)
    sdl = np.asarray(st["sdl"]).sum(axis=(0, 1, 2, 4))
    return rec, sdl


def test_seedlings_at_counted_pace_are_unchanged():
    """On optimal open ground (r_site >= 1, full light, unbrowsed), count_once='extra' charges zero extra deaths."""
    for s_end, s_pace in (("lowland", None), ("hill", "hold")):
        rec_t, sdl_t = _open_run(True, bitten=0.0, seedling_end=s_end, seedling_pace=s_pace)
        rec_e, sdl_e = _open_run("extra", bitten=0.0, seedling_end=s_end, seedling_pace=s_pace)
        assert np.allclose(rec_e, rec_t, rtol=1e-6)
        assert np.allclose(sdl_e, sdl_t, rtol=1e-6)


def test_held_back_seedlings_die_under_extra():
    """Seedlings slowed by browsing or cold suffer background deaths instead of waiting at no risk."""
    rec_b0, sdl_b0 = _open_run(True, bitten=0.8, seedling_end="lowland")
    rec_b1, sdl_b1 = _open_run("extra", bitten=0.8, seedling_end="lowland")
    assert (rec_b1 < rec_b0).all() and (sdl_b1 < sdl_b0).all()

    cold = {"t_mean": 4.5, "t_amp": 5.8, "precip": 2200.0}
    rec_c0, sdl_c0 = _open_run(True, bitten=0.0, seedling_end="lowland", site=cold)
    rec_c1, sdl_c1 = _open_run("extra", bitten=0.0, seedling_end="lowland", site=cold)
    assert (rec_c1 < rec_c0).all() and (sdl_c1 < sdl_c0).all()


def test_boxes_accepts_count_once_extra_without_changing_preset_hash():
    from weald.run.boxes import HASH, boxes

    cfg, name = boxes(young_end="low", seedling_end="hill", bog="none", drought_slopes="runs",
                      changes={"count_once": "extra"})
    assert cfg["count_once"] == "extra" and HASH in name and "changes={'count_once': 'extra'}" in name


def test_standing_holds_the_doomed_and_keeps_the_count():
    """At the open pace the yearly arrivals at 1.3 m stay on the count, with more seedlings standing. Within 5 %, not
    exactly, since the crop still grows here and the deaths shift the ages at arrival; the exact share is tested below."""
    rec_t, sdl_t = _open_run(True, seedling_end="lowland")
    rec_s, sdl_s = _open_run("standing", seedling_end="lowland")
    assert (sdl_s > 1.2 * sdl_t).all()
    a, b = (_open_run(c, years=50)[0] - _open_run(c, years=49)[0] for c in (True, "standing"))
    assert np.allclose(a, b, rtol=0.05)


def test_seedling_lives_is_what_the_stage_lets_through():
    from weald.processes import rates

    pace = np.array([rates.SEEDLING_PACE_PINE["hold"], (1.0,) * 13, (1.0,) * 13])
    years = np.array([9.0, 3.0, np.nan])
    lives = rates.seedling_lives(years, pace, 0.1)
    assert lives[2] == 1
    for t in (0, 1):
        x, out = np.eye(13)[0], 0.0
        for _ in range(400):
            x, o = rates.seedling_step(x, rates.H0 / years[t] * pace[t], 0.1)
            out += float(o)
        assert np.isclose(out, lives[t], rtol=1e-4)
    assert np.allclose(rates.seedling_lives(years, pace, 0.0), 1)


def test_standing_refusals():
    from weald.run.boxes import HASH, boxes

    g = SyntheticGround.sites([{}], patches=1)
    kw = dict(lib=taxa(["pine"]), establishment="counted_young", entry_cap="none", young_end="high")
    with pytest.raises(ValueError, match="seedling_stage"):
        runner("bins", g, count_once="standing", **kw)
    with pytest.raises(ValueError, match="seedling_death"):
        runner("bins", g, count_once=True, seedling_stage=True, seedling_death=0.2, **kw)
    with pytest.raises(ValueError, match="more seedlings than seeds"):
        runner("bins", g, count_once="standing", seedling_stage=True, seedling_pace="hold", seedling_death=0.5, **kw)
    cfg, name = boxes(young_end="low", seedling_end="hill", bog="none", drought_slopes="runs",
                      changes={"count_once": "standing", "seedling_death": 0.15})
    assert HASH in name and cfg["seedling_death"] == 0.15


def test_four_losses_restore_one_pine_cohort():
    g = SyntheticGround.sites([{}], patches=1)
    kw = dict(establishment="counted_young", entry_cap="none", young_end="high",
              count_once="pine_four", seedling_stage=True, seedling_end="hill", seedling_pace="hold")
    with pytest.raises(ValueError, match="pine alone"):
        runner("bins", g, lib=taxa(["pine", "birch"]), **kw)
    for death in (0., .1, .19):
        m = runner("bins", g, lib=taxa(["pine"]), seedling_death=death, **kw).model
        assert m._sd_enter[0] * (1 - death)**4 == pytest.approx(1.)
    with pytest.raises(ValueError, match="more seedlings than seeds"):
        runner("bins", g, lib=taxa(["pine"]), seedling_death=.99, **kw)


def test_pine_four_matches_one_year_of_seed_rain_after_four_losses():
    g = SyntheticGround.sites([{"t_mean": 10., "t_amp": 6.5, "precip": 1200.}], patches=1)
    totals = []
    for count in (True, "pine_four"):
        r = runner("bins", g, lib=taxa(["pine"]), number="expected", seed_rain=1., seed_rain_years=1,
                   establishment="counted_young", entry_cap="none", young_end="high", count_once=count,
                   seedling_stage=True, seedling_end="hill", seedling_pace="hold", disturbance="none")
        st, _, _ = r.run(range(5), seed=1)
        totals.append(float(np.asarray(st["sdl"]).sum()))
        if count == "pine_four":
            later, _, _ = r.run(range(5, 6), state=st, seed=1)
            assert float(np.asarray(later["sdl"]).sum()) == pytest.approx(.9 * totals[-1], rel=1e-5)
    assert totals[0] > 0
    assert totals[1] == pytest.approx(totals[0], rel=1e-5)
