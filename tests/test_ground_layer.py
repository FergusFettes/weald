import jax.numpy as jnp
import numpy as np
import pytest

from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround
from weald.processes import ground_layer

SITES = [{"t_mean": 9.0, "precip": 850.0}, {"t_mean": 7.0, "precip": 1200.0, "soil_depth": 0.5}]


def _run(years=12, **kw):
    run = runner("bins", SyntheticGround.sites(SITES, patches=2), seed_rain=1.0, **kw)
    st, raw, _ = run.run(range(years), seed=1)
    return run, st, raw


def test_off_adds_no_state():
    _, st, _ = _run(3)
    assert not any(k.startswith("gl_") for k in st)


def test_mass_balances_month_by_month():
    run, st, _ = _run(ground_layer="simple", ground_fields=ground_layer.FIELDS)
    g = run.ground_table(st)
    live, dead = g["live"], g["dead"]
    d_live = np.diff(live, axis=-1)
    d_dead = np.diff(dead, axis=-1)
    assert np.allclose(d_live, g["growth"][..., 1:] - g["to_dead"][..., 1:], atol=1e-6)
    assert np.allclose(d_dead, g["to_dead"][..., 1:] - g["decayed"][..., 1:], atol=1e-6)
    assert (live >= 0).all() and (dead >= 0).all()


def test_treeless_water_grows_nothing():
    run, st, _ = _run(ground_layer="simple")
    water = [c.name for c in run.model.classes].index("water")
    assert float(np.abs(np.asarray(st["gl_live"])[..., water, :]).sum()) == 0.0


def test_ground_holds_seedlings_back():
    _, _, off = _run(30)
    _, _, on = _run(30, ground_layer="simple")
    from weald.run.runner import RAW
    assert np.asarray(on)[..., RAW.index("recruits")].sum() < np.asarray(off)[..., RAW.index("recruits")].sum()


def test_closing_amounts_are_the_truth():
    run, st, _ = _run(ground_layer="simple")
    frac = np.asarray(st["frac"])
    held = (np.asarray(st["gl_live"]) * frac[..., None]).sum(-2)
    st2 = run.set_ground(st, held * 0.5, np.zeros_like(held))
    assert np.allclose((np.asarray(st2["gl_live"]) * frac[..., None]).sum(-2), held * 0.5)
    assert float(np.asarray(st2["gl_dead"]).sum()) == 0.0
    st3, _, _ = run.run(range(12, 13), seed=1, state=st2)  # grazed grass regrows
    assert float(np.asarray(st3["gl_live"]).sum()) > 0


def test_grazed_grass_regrows_slower_but_stays_young():
    gl = {k: jnp.asarray(v, float) for k, v in ground_layer.load()[1].items()}
    K = len(gl["g"])
    gs = ground_layer.init((1,), 1, K)
    site, floor, on = jnp.ones((1, 1, K)), jnp.ones((1, 1)), jnp.ones((1, 1))
    tas = jnp.full((1, 1, 12), 10.0)
    for _ in range(3):
        gs, _ = ground_layer.year(gs, tas, floor, site, on, gl)
    grazed = gs | {"gl_live": gs["gl_live"] * 0.2}
    a, _ = ground_layer.year(gs, tas, floor, site, on, gl)
    b, _ = ground_layer.year(grazed, tas, floor, site, on, gl)
    i = ground_layer.FIELDS.index
    grass = 0
    assert float(b["gl_month"][..., grass, 0, i("growth")].sum()) <= float(a["gl_month"][..., grass, 0, i("growth")].sum())
    assert float(b["gl_month"][..., grass, 0, i("age")].sum()) <= float(a["gl_month"][..., grass, 0, i("age")].sum())


def test_fire_burns_the_ground_layer():
    run, st, _ = _run(ground_layer="simple")
    st2, _ = run.burn(st, np.ones(run.grid.shape), np.full(run.grid.shape, 500.0))
    gl = run.model.gl
    assert np.allclose(np.asarray(st2["gl_live"]), np.asarray(st["gl_live"]) * (1 - np.asarray(gl["burn_live"])))
    assert np.allclose(np.asarray(st2["gl_dead"]), np.asarray(st["gl_dead"]) * (1 - np.asarray(gl["burn_dead"])))


def test_refuses_other_drivers():
    with pytest.raises(ValueError, match="ground layer"):
        runner("bins", SyntheticGround.sites(SITES), ground_layer="simple", drivers="degree_day_drought")


def test_a_kind_grows_only_once_it_has_arrived():
    gl = {k: jnp.asarray(v, float) for k, v in ground_layer.load()[1].items()}
    K = len(gl["g"])
    gs = ground_layer.init((1,), 1, K)
    site, floor, on, tas = jnp.ones((1, 1, K)), jnp.ones((1, 1)), jnp.ones((1, 1)), jnp.full((1, 1, 12), 10.0)
    never, _ = ground_layer.year(gs, tas, floor, site, on, gl, jnp.ones((1, 1, K)))
    assert float(never["gl_live"].sum()) == 0.0 and float(never["gl_here"].sum()) == 0.0
    now, _ = ground_layer.year(gs, tas, floor, site, on, gl, jnp.zeros((1, 1, K)))
    assert (np.asarray(now["gl_live"]) > 0).all()
    later, _ = ground_layer.year(now, tas, floor, site, on, gl, jnp.ones((1, 1, K)))  # once here, it stays
    assert (np.asarray(later["gl_here"]) == 1).all()


def test_month_table_keeps_only_the_chosen_fields():
    run, st, _ = _run(2, ground_layer="simple")
    assert st["gl_month"].shape[-1] == 4
    assert set(run.ground_table(st)) == {"live", "dead", "cover", "height", "kinds", "floor"}


def test_poor_soil_holds_grass_back_more_than_heather():
    import jax.numpy as jnp
    from weald.processes import rates
    from weald.processes import ground_layer
    k, gp, _ = ground_layer.load("ground4")
    f = np.asarray(rates.f_nitrogen(jnp.asarray(40.0), jnp.asarray(gp["ntol"])))
    k = list(k)
    assert f[k.index("grass")] < f[k.index("dwarf_shrub")]


def test_twelve_months_are_the_year():
    run, st, _ = _run(ground_layer="simple", ground_step="months", ground_fields=ground_layer.FIELDS)
    f = {k: v[0] for k, v in run.forcing(range(12, 13)).items()}
    p = run.model.live(run.params)
    by_year, est = run.model._ground(st, f, st["gl_floor"], p, run.gcell, jnp.uint32(1), jnp.uint32(12))
    by_month = st
    for m in range(12):
        by_month, table = run.ground_month(by_month, m, 12, seed=1)
    for k in ("gl_live", "gl_dead", "gl_age", "gl_ref", "gl_here", "gl_month"):
        np.testing.assert_allclose(np.asarray(by_month[k]), np.asarray(by_year[k]), rtol=1e-12, atol=0)
    np.testing.assert_allclose(np.asarray(by_month["gl_est"]), np.asarray(est), rtol=1e-12)
    assert set(table) == {"kinds", *ground_layer.FIELDS}


def test_months_then_the_tree_year():
    run, st, _ = _run(ground_layer="simple", ground_step="months")
    for y in (12, 13):
        for m in range(12):
            st, table = run.ground_month(st, m, y, seed=1)
        st = run.set_ground(st, *(np.asarray(table[k]).mean(-2) * 0.5 for k in ("live", "dead")))
        st, raw, _ = run.run(range(y, y + 1), seed=1, state=st)
    assert np.isfinite(np.asarray(st["gl_live"])).all() and float(np.asarray(st["gl_live"]).sum()) > 0
    with pytest.raises(ValueError):
        _run(1, ground_layer="simple")[0].ground_month(st, 0, 14)


def test_a_poor_month_slows_grazed_and_ungrazed_alike():
    run, st, _ = _run(ground_layer="simple", ground_step="months")
    st1, t1 = run.ground_month(st, 0, 12, seed=1)
    for m in range(1, 6):
        st1, t1 = run.ground_month(st1, m, 12, seed=1)
    st2, t2 = run.ground_month(st1, 6, 12, seed=1, much=1.0)
    st3, t3 = run.ground_month(st1, 6, 12, seed=1, much=0.5)
    g = np.asarray(t2["growth"])
    np.testing.assert_allclose(np.asarray(t3["growth"])[g > 0], 0.5 * g[g > 0], rtol=1e-9)
    assert float(np.asarray(st3["gl_ref"]).sum()) < float(np.asarray(st2["gl_ref"]).sum())


def test_full_light_grows_no_more_than_the_measured_potential():
    """g is a measured yearly growth: a kind in full light, on a full site, with little leaf, grows g x its month share."""
    gl = {k: jnp.asarray(v, float) for k, v in ground_layer.load()[1].items()}
    K = len(gl["g"])
    gs = ground_layer.init((1,), 1, K)
    gs = gs | {"gl_here": jnp.ones_like(gs["gl_live"])}
    site, floor, on = jnp.ones((1, 1, K)), jnp.ones((1, 1)), jnp.ones((1, 1))
    m = 5
    _, row, _ = ground_layer.month(gs, m, jnp.full((1, 1), 10.0), floor, site, on, gl)
    grew = np.asarray(row[..., ground_layer.FIELDS.index("growth")]).ravel()
    pot = np.asarray(gl["g"] * gl["grow"][:, m])
    assert (grew <= pot * (1 + 1e-9)).all() and np.allclose(grew[pot > 0], pot[pot > 0], rtol=0.05)


def test_ground5_is_ground4_and_bramble_with_its_own_light_curve():
    n4, p4, _ = ground_layer.load("ground4")
    n5, p5, _ = ground_layer.load("ground5")
    assert n5 == n4 + ["bramble"] and (p5["k_light"][:-1] == 0).all() and p5["k_light"][-1] > 0
    for k in p4:
        np.testing.assert_array_equal(p5[k][:-1], p4[k])
