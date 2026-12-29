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


def _open_run(count_once, bitten=0.0, seedling_end="lowland", site=None, years=25):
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
               seedling_stage=True, seedling_end=seedling_end, observe="domain")
    st, raw, _ = r.run(range(years), seed=1)
    rec = np.asarray(raw[..., RAW.index("recruits")]).sum(axis=0)
    sdl = np.asarray(st["sdl"]).sum(axis=(0, 1, 2, 4))
    return rec, sdl


def test_seedlings_at_counted_pace_are_unchanged():
    """On optimal open ground (r_site >= 1, full light, unbrowsed), extra-year mortality is zero."""
    rec_t, sdl_t = _open_run(True, bitten=0.0, seedling_end="lowland")
    for mode in ("extra", "counted"):
        rec_m, sdl_m = _open_run(mode, bitten=0.0, seedling_end="lowland")
        assert np.allclose(rec_m, rec_t, rtol=1e-6)
        assert np.allclose(sdl_m, sdl_t, rtol=1e-6)
    # Under hill seedling_end, "extra" still charges zero at pace = 1 while "counted" charges against lowland pace.
    rec_th, sdl_th = _open_run(True, bitten=0.0, seedling_end="hill")
    rec_eh, sdl_eh = _open_run("extra", bitten=0.0, seedling_end="hill")
    rec_ch, sdl_ch = _open_run("counted", bitten=0.0, seedling_end="hill")
    assert np.allclose(rec_eh, rec_th, rtol=1e-6) and np.allclose(sdl_eh, sdl_th, rtol=1e-6)
    assert (rec_ch < rec_th).all() and (sdl_ch < sdl_th).all()


def test_held_back_seedlings_die_under_extra_and_counted():
    """Seedlings slowed by browsing or cold suffer background deaths instead of accumulating at no risk."""
    rec_b0, sdl_b0 = _open_run(True, bitten=0.8, seedling_end="lowland")
    rec_c0, sdl_c0 = _open_run(True, bitten=0.0, seedling_end="lowland", site={"t_mean": 4.5, "t_amp": 5.8, "precip": 2200.0})
    for mode in ("extra", "counted"):
        rec_b, sdl_b = _open_run(mode, bitten=0.8, seedling_end="lowland")
        rec_c, sdl_c = _open_run(mode, bitten=0.0, seedling_end="lowland", site={"t_mean": 4.5, "t_amp": 5.8, "precip": 2200.0})
        assert (rec_b < rec_b0).all() and (sdl_b < sdl_b0).all()
        assert (rec_c < rec_c0).all() and (sdl_c < sdl_c0).all()
