import numpy as np
import pytest

import jax.numpy as jnp

from weald.processes import rates

MORT = ("background_max_age", "slow_growth_forclim", "growth_table", "cold_dieback", "flood_stress", "shade_young")


def _stand(kinds, plant, years=1, sites=None, rep="bins", **kw):
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.taxa.library import load
    g = SyntheticGround.sites(sites or [{}] * 4, patches=1, cell_m=30.0)
    young = dict(young_light="counted", young_hazel_l0=0.008, mortality=MORT) | kw
    extra = dict(n_bins=10, bin_move="mean") if rep == "bins" else dict(vigour_sd=0.0)
    r = runner(rep, g, lib=load("british15").subset(kinds), seed_rain=0.0, number="expected" if rep == "bins" else "whole",
               growth_budget="light", light_even=True, est_light="score", disturbance_interval=None, **extra, **young)
    st = r.init_state()
    for k, (n, h) in plant.items():
        st, _ = r.plant(st, k, np.full(st["frac"].shape, n), h)
    return r, st


def test_the_young_lines_read_back_from_the_table():
    tab = rates.young_l0_table(["elm", "pine", "hazel", "beech", "lime"], [3.53, 1.67, 3.53, 4.56, 4.18], hazel=0.026)
    assert tuple(tab[0]) == rates.YOUNG_L0["elm"] and tuple(tab[2]) == (0.026,) * 3
    assert np.allclose(tab[3], tab[4] * 0 + rates.young_l0_table(["holly"], [4.18])[0])  # beech held at lime's score on the line
    a, b, c = (jnp.asarray(tab[:, j]) for j in range(3))
    assert np.allclose(rates.young_l0_at(jnp.asarray(2.0), a, b, c), tab[:, 1])
    assert np.allclose(rates.young_l0_at(jnp.asarray(0.3), a, b, c), tab[:, 0]) and np.allclose(rates.young_l0_at(jnp.asarray(9.0), a, b, c), tab[:, 2])
    l0 = 0.01
    for m in (3.0, 10.0):
        assert float(rates.young_shade_p(jnp.asarray(l0), l0, 0.3, m)) == pytest.approx(0.3)
        assert float(rates.young_shade_p(jnp.asarray(m * l0), l0, 0.3, m)) == pytest.approx(0.0, abs=1e-6)
        assert float(rates.young_shade_p(jnp.asarray(l0 / 3), l0, 0.3, m)) == pytest.approx(min(0.9, 0.3 * (1 + np.log(3) / np.log(m))))
    assert float(rates.young_weight(jnp.asarray(2.0))) == 1 and float(rates.young_weight(jnp.asarray(4.0))) == 0.5 and float(rates.young_weight(jnp.asarray(6.0))) == 0


def test_entry_is_at_the_darkest_living_light_at_one_point_three_metres():
    r, _ = _stand(["elm", "pine", "oak"], {})
    bar = np.asarray(r.model.params0["est_bar"])
    for i, t in enumerate(r.model.taxa):
        want = np.exp(np.interp(1.3, rates.YOUNG_H, np.log(rates.YOUNG_L0[t])))
        assert bar[i] == pytest.approx(want, rel=1e-6)


def test_young_lime_dies_of_shade_far_less_than_young_pine_at_one_percent():
    p_lime = rates.young_shade_p(jnp.asarray(0.01), rates.young_l0_at(jnp.asarray(2.0), *(jnp.asarray(v) for v in rates.YOUNG_L0["lime"])), 0.3, 3.0)
    p_pine = rates.young_shade_p(jnp.asarray(0.01), rates.young_l0_at(jnp.asarray(2.0), *(jnp.asarray(v) for v in rates.YOUNG_L0["pine"])), 0.3, 3.0)
    assert float(p_pine) == pytest.approx(0.9) and float(p_lime) < 0.3 * float(p_pine)


def test_a_young_birch_on_ground_too_cold_or_dry_dies_as_under_todays_rule():
    for site in ({"t_mean": -1.0}, {"precip": 120.0}):  # wet ground does not kill birch under today's rule either
        got = {}
        for yl in ("forclim", "counted"):
            kw = {} if yl == "counted" else dict(young_light="forclim", mortality=MORT[:-1])
            r, st = _stand(["birch"], {"birch": (20.0, 1.5)}, sites=[site] * 4, **kw)
            n0 = float(np.asarray(st["n"]).sum())
            st, raw, _ = r.run(range(12), state=st, seed=1)
            got[yl] = float(np.asarray(st["n"]).sum()) / n0
        assert got["forclim"] < 0.5, (site, got)  # today's rule kills there
        assert got["counted"] <= got["forclim"] * 1.1 + 0.01, (site, got)


def test_no_kind_dies_of_shade_in_full_light_at_any_height_or_m():
    for t, row in rates.YOUNG_L0.items():
        for h in (0.5, 1.5, 3.5, 5.0, 8.0):
            l0 = rates.young_l0_at(jnp.asarray(h), *(jnp.asarray(v) for v in row))
            for m in (3.0, 10.0, 30.0):
                assert float(rates.young_shade_p(jnp.asarray(1.0), l0, 0.3, m)) == 0.0, (t, h, m)


def test_sites_refuse_a_setting_they_do_not_know():
    from weald.ground.synthetic import SyntheticGround
    with pytest.raises(ValueError, match="gdd5"):
        SyntheticGround.sites([{"gdd5": 400.0}])


def test_an_open_hazel_thicket_still_thins():
    r, st = _stand(["hazel"], {"hazel": (50000 * 0.09, 3.0)})
    n0 = float(np.asarray(st["n"]).sum())
    st, raw, _ = r.run(range(30), state=st, seed=1)
    assert float(np.asarray(st["n"]).sum()) < 0.7 * n0


def test_classes_and_single_trees_lose_young_elm_alike_under_the_same_shade():
    out = {}
    for rep in ("bins", "individuals"):
        r, st = _stand(["elm", "hazel"], {"hazel": (150.0, 7.0), "elm": (40.0, 1.5)}, rep=rep)
        n0 = np.asarray(st["n"]).reshape(-1, *st["n"].shape[-2:]) if rep == "bins" else None
        st1, raw, _ = r.run(range(5), state=st, seed=1)
        from weald.core.model import RAW
        e = list(r.model.taxa).index("elm")
        out[rep] = float(np.asarray(raw)[..., RAW.index("stems")][-1].reshape(-1, 2)[:, e].sum())
    assert out["individuals"] == pytest.approx(out["bins"], rel=0.25), out


def test_shade_young_must_go_with_counted_and_hazel_must_be_named():
    with pytest.raises(ValueError, match="shade_young"):
        _stand(["elm"], {}, mortality=MORT[:-1])
    with pytest.raises(ValueError, match="young_hazel_l0"):
        _stand(["hazel"], {}, young_hazel_l0=None)


def test_a_nought_crop_is_refused():
    import pytest
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.taxa.library import load
    g = SyntheticGround.sites([{"t_mean": 9.0, "precip": 850}], patches=1)
    with pytest.raises(ValueError, match="not over nought"):
        runner("bins", g, lib=load("british15").subset(["hazel", "elm"]), establishment="counted_young", crops=(("hazel", 2.0), ("elm", 0.0)),
               young_m2=(("hazel", 0.11), ("elm", 0.036)))


def test_hazel_from_seed_needs_more_light_than_the_grown_bush():
    from weald.processes import rates
    t = rates.young_l0_table(["hazel"], [5.0], hazel=0.008, hazel_seed=0.10)
    assert t[0].tolist() == [0.10, 0.008, 0.008]
    assert rates.young_l0_table(["hazel"], [5.0], hazel=0.008)[0].tolist() == [0.008] * 3
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.taxa.library import load
    kw = dict(lib=load("british15").subset(["hazel", "oak"]), young_light="counted", mortality=("background_max_age", "shade_young"), young_hazel_l0=0.008)
    g = SyntheticGround.sites([{}], patches=1)
    two, one = runner("individuals", g, young_hazel_seed=0.10, **kw).params, runner("individuals", g, **kw).params
    assert float(two["est_bar"][0]) == pytest.approx(0.10) and float(one["est_bar"][0]) == pytest.approx(0.008)
    assert float(two["est_bar"][1]) == float(one["est_bar"][1]) and float(two["yl2"][0]) == pytest.approx(0.008)
    with pytest.raises(ValueError, match="young_hazel_seed"):
        runner("individuals", g, young_hazel_seed=0.10, lib=load("british15").subset(["hazel"]))


def test_oak_young_by_name():
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.taxa.library import load
    g, lib = SyntheticGround.sites([{}], patches=1), load("british15").subset(["oak", "birch"])
    for end, v in (("counted", 0.002), ("by_seeds", 0.065), ("bench_high", 0.13)):
        r = runner("individuals", g, lib=lib, establishment="counted_young", young_oak=end, young_m2=(("birch", 0.38),))
        assert r.model._young_m2[0] == pytest.approx(v)
    with pytest.raises(ValueError, match="no young a m2"):
        runner("individuals", g, lib=lib, establishment="counted_young", young_oak="counted")  # birch has none
    with pytest.raises(ValueError, match="young_oak"):
        runner("individuals", g, lib=lib, establishment="counted_young", young_oak="counted", young_m2=(("oak", 0.002),))
    with pytest.raises(ValueError, match="young_oak"):
        runner("individuals", g, lib=lib, young_oak="counted")
