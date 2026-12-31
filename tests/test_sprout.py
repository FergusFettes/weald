import numpy as np

from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround
from weald.taxa.library import load


def _params(**kw):
    g = SyntheticGround.sites([{"t_mean": 9.5, "precip": 800}], patches=2)
    r = runner("bins", g, lib=load("british15").subset(["hazel", "oak", "pine"]), resprout="stump", growth_state="diameter", **kw)
    return {k: np.asarray(r.model.params0[k]) for k in ("sprout_p", "sprout_d0", "sprout_d1")}


def test_sprouts_wait_for_the_youngest_age_and_only_listed_taxa_sprout():
    age, rec = _params(sprout_from="age"), _params()
    assert (age["sprout_d0"][:2] > rec["sprout_d0"][:2]).all()
    hazel = _params(sprout_taxa=("hazel",))
    np.testing.assert_allclose(hazel["sprout_p"], [1.0, 0.0, 0.0])
    np.testing.assert_allclose(_params(sprout_table="2015", sprout_taxa=("hazel",))["sprout_p"], [0.95, 0.0, 0.0])


def _sprouts(mortality):
    import jax.numpy as jnp

    g = SyntheticGround.sites([{"t_mean": 9.5, "precip": 800}], patches=2)
    r = runner("bins", g, lib=load("british15").subset(["hazel"]), resprout="stump", growth_state="diameter",
               number="expected", mortality=mortality, seed_rain=0.0)
    st = r.init_state(0)
    n = jnp.zeros_like(st["n"]).at[..., 0, 4].set(50.0)  # hazel stems in a class inside its sprouting sizes
    d = jnp.where(n > 0, 20.0, st["d"]) if "d" in st else None
    st = st | {"n": n} | ({"d": d} if d is not None else {})
    st, _, _ = r.run(range(0, 1), state=st)
    return float(np.asarray(st["n"])[..., 0, :2].sum())


def test_a_stem_dead_of_slow_growth_leaves_no_sprout_and_one_dead_of_age_does():
    assert _sprouts(("slow_growth_forclim",)) == 0.0
    assert _sprouts(("background_max_age",)) > 0.0


def test_oak_sprouts_less_from_big_stumps():
    from weald.processes import rates

    xs, ys = rates.SPROUT_BY_D["oak"]
    assert list(ys) == sorted(ys, reverse=True) and ys[0] < 0.85 and xs[0] == 2.0


def test_a_stem_small_enough_to_browse_is_wide_enough_to_sprout_and_browsing_leaves_no_stump():
    from weald.processes import rates

    p = _params()
    assert (p["sprout_d0"][:2] <= rates.D_REC + 1e-9).all()  # no lower limit found: from the recruit width
    assert rates.STUMP_LEFT["browsed"] == 0.0  # a browse-killed plant failed to regrow (harmer2001)


def _stools(rep, keep):
    g = SyntheticGround.sites([{}] * 4, patches=1, cell_m=30.0)
    kw = dict(stool_keep=True, resprout="stump", sprout_from="age") if keep else {}
    r = runner(rep, g, lib=load("british15").subset(["oak", "hazel"]), growth_state="diameter", seed_rain=0.0,
               disturbance_interval=None, growth_budget="light", light_even=True, **kw)
    st = r.init_state()
    st, _ = r.plant(st, "oak", np.full(g.grid.shape, 9.0), 18.0, seed=1)
    st, _ = r.plant(st, "hazel", np.full(g.grid.shape, 18.0), 4.0, seed=1)
    st, raw, _ = r.run(range(60), state=st, seed=1)
    from weald.core.model import RAW
    return float(np.asarray(raw[-1][..., 1, RAW.index("stems")]).sum())


def test_a_stool_outlives_its_shaded_stems_in_a_slot_and_in_a_class():
    for rep in ("individuals", "bins"):
        assert _stools(rep, True) > _stools(rep, False), rep


def test_stool_keep_needs_stumps():
    import pytest
    g = SyntheticGround.sites([{}])
    with pytest.raises(ValueError, match="stool_keep"):
        runner("bins", g, growth_state="diameter", stool_keep=True)


def test_oak_rate_replaces_the_diameter_curve():
    from weald.core.model import RAW

    g = SyntheticGround.sites([{}], patches=1, cell_m=30.0)
    r = runner("bins", g, lib=load("british15").subset(["oak"]), growth_state="diameter",
               number="expected", mortality=("background_max_age",), seed_rain=0.0, est_cap=0.0,
               disturbance_interval=None, resprout="stump", sprout_rates=(("oak", 2.0),))
    st, _ = r.plant(r.init_state(), "oak", np.full(g.grid.shape, 5.0), 12.0, dbh=20.0, seed=1)
    _, raw, _ = r.run(range(1), state=st)
    deaths = np.asarray(raw)[..., RAW.index("age")].sum()
    assert deaths > 0
    np.testing.assert_allclose(np.asarray(raw)[..., RAW.index("recruits")].sum(), 2 * deaths)


def test_top_kill_requires_stump_sprouting_and_a_known_split():
    import pytest

    g = SyntheticGround.sites([{}])
    for option in ("split", "all", "unknown"):
        with pytest.raises(ValueError, match="top_kill"):
            runner("bins", g, top_kill=option)


class _Shock(SyntheticGround):
    def forcing(self, years):
        shape = (len(years),) + self.grid.shape
        return super().forcing(years) | {
            "burned": np.full(shape, 0.5), "fire_intensity": np.full(shape, 3000.), "gust": np.full(shape, 80.)
        }


def test_fire_then_wind_sprout_disjoint_losses_and_keep_stem_accounts():
    from weald.core.model import RAW

    g = _Shock.sites([{}])
    for mode, fire, snap in (("off", 0., 0.), ("split", 0.8, 0.5), ("all", 1., 1.)):
        r = runner("bins", g, lib=load("british15").subset(["birch", "pine"]), growth_state="diameter",
                   number="expected", resprout="stump", mortality=(), est_cap=0., disturbance="storm+fire",
                   storm_rule="quine", top_kill=mode)
        state = r.init_state()
        for kind in r.lib.names:
            state, _ = r.plant(state, kind, np.full(g.grid.shape, 20.), 20.)
        _, raw, _ = r.run(range(1), state=state)
        burnt, felled, lost, new = (raw[..., RAW.index(k)].reshape(-1, 2).sum(0)
                                    for k in ("burnt", "felled", "deaths", "recruits"))
        assert (burnt > 0).all() and (felled > 0).all()
        np.testing.assert_allclose(lost, burnt + felled)
        assert (lost <= 20.000001).all()
        np.testing.assert_allclose(new, [0.87 * (fire * burnt[0] + snap * felled[0]), 0.])


def test_snapped_oaks_use_the_diameter_before_slots_are_cleared():
    from weald.core.model import RAW
    from weald.processes.rates import SPROUT_BY_D

    g = _Shock.sites([{}])
    r = runner("individuals", g, lib=load("british15").subset(["oak"]), growth_state="diameter",
               resprout="stump", mortality=(), est_cap=0., disturbance="storm", storm_rule="quine",
               top_kill="split")
    for d, p in zip(*SPROUT_BY_D["oak"]):
        if d < 20:
            continue
        st, _ = r.plant(r.init_state(), "oak", np.full(g.grid.shape, 50.), 21., dbh=d)
        _, raw, _ = r.run(range(1), state=st)
        assert raw[..., RAW.index("felled")].sum() == 50
        assert abs(raw[..., RAW.index("recruits")].sum() - 25 * p) < 1


def test_roots_and_shoots_are_different_counts():
    from weald.processes.rates import disturbance_fates

    # Pine, a partial sprouter, a stool with two shoots. No extra plant for the second shoot.
    for cause, share in (("burn", 0.8), ("blow", 0.5)):
        live, dead, shoots = disturbance_fates(10., cause, "split", np.array([0., 0.5, 2.]))
        np.testing.assert_allclose(live, share * np.array([0., 5., 10.]))
        np.testing.assert_allclose(live + dead, 10.)
        np.testing.assert_allclose(shoots, share * np.array([0., 5., 20.]))
