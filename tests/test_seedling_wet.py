import numpy as np
import pytest

from weald.bench.common import make, recipe, taxa
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.run.boxes import REP, boxes

DEPTHS = (0.0, 0.07, 0.35, 0.43, 0.5)


def _grown(rule, water=True, **extra):
    """Yearly rise in height (classes) of one seedling per kind at DEPTHS, open ground."""
    import jax.numpy as jnp

    g = SyntheticGround.sites([dict(t_mean=7.0, precip=1200.0, wetness=1.0)] * len(DEPTHS), cell_m=30.0)
    cfg, _ = boxes(young_end="low", seedling_end="hill", bog="thin", drought_slopes=g.pet_form,
                   changes=dict(slots=240, leaf_crown=(), drought_keep=(), seedling_wet=rule) | extra, light_even=True, seed_rain=0.0)
    r = make(recipe(REP), g, lib=taxa(["pine", "birch", "rowan"]), **cfg)
    m, p, st = r.model, r.model.live(r.params), r.init_state(0)
    f = {k: jnp.asarray(v[0]) for k, v in g.forcing(range(1)).items()}
    f |= {"dams": jnp.full(g.grid.shape, 12.0), "gyc_share": jnp.ones(g.grid.shape), "gust": jnp.zeros(f["site_fraction"].shape)}
    if water:
        f["water_depth"] = jnp.broadcast_to(jnp.asarray(DEPTHS)[:, None, None, None], f["site_fraction"].shape + (12,))
    m._need(f)
    floor, drv = m._rates(st, f, p)[4:6]
    _, after = m._seedlings(st | {"sdl": st["sdl"].at[..., 3].set(1.0)}, jnp.zeros_like(drv["est_ok"]), floor, drv, f, p)
    up = np.asarray(after["sdl"]) @ (np.arange(len(rates.SEEDLING_EDGES) - 1) - 3)
    return {k: up[:, 0, 2, j] for j, k in enumerate(r.lib.names)}


def test_seedlings_grow_by_the_measured_leaders_and_wet_ground_counts_once():
    guess, hard, kind, paired = (_grown(rule) for rule in (None, "hard", "kind", "paired"))
    share = hard["pine"] / hard["pine"][-1]
    np.testing.assert_allclose(share[1:4], [5.5 / 13.5, 12.3 / 13.5, 1.0], atol=0.01)  # pearson2011
    np.testing.assert_allclose(hard["birch"] / hard["birch"][-1], share, rtol=1e-5)
    np.testing.assert_allclose(kind["pine"], hard["pine"])
    assert kind["birch"][1] > hard["birch"][1] and kind["birch"][2] == pytest.approx(kind["birch"][-1])
    assert (hard["birch"][:2] < paired["birch"][:2]).all() and (paired["birch"][:2] < kind["birch"][:2]).all()
    np.testing.assert_allclose(paired["birch"][2:], kind["birch"][2:])  # they part only above 11.7 cm
    np.testing.assert_allclose(hard["pine"][-1], guess["pine"][-1])  # no water in reach: nothing changes
    np.testing.assert_allclose(hard["rowan"], guess["rowan"])


def test_pine_leaders_alone_leave_birch_and_rowan_on_the_original_wet_rule():
    original, pine, paired = (_grown(rule) for rule in (None, "pine", "paired"))
    np.testing.assert_array_equal(pine["pine"], paired["pine"])
    for kind in ("birch", "rowan"):
        np.testing.assert_array_equal(pine[kind], original[kind])
    assert pine["pine"][1] != pytest.approx(original["pine"][1])
    assert pine["birch"][1] != pytest.approx(paired["birch"][1])


def test_seedling_wet_refuses_ground_without_water_and_bad_names():
    with pytest.raises(ValueError, match="seedling_wet reads the ground's water_depth"):
        _grown("hard", water=False)
    with pytest.raises(ValueError, match="seedling_wet"):
        _grown("wet")
    with pytest.raises(ValueError, match="needs seedling_stage"):
        _grown("hard", seedling_stage=False, seedling_pace=None)


def test_the_runner_hands_water_to_seedlings_under_any_wet_rule():
    g = SyntheticGround.sites([dict(t_mean=7.0, precip=1200.0, wetness=1.0)], cell_m=30.0)
    plain = g.forcing

    def forcing(years):
        f = plain(years)
        return f | {"water_depth": np.full(np.shape(f["site_fraction"]) + (12,), 0.2),
                    "dams": np.full(g.grid.shape, 12.0), "gyc_share": np.ones(g.grid.shape)}

    g.forcing = forcing
    cfg, _ = boxes(young_end="low", seedling_end="hill", bog="none", drought_slopes=g.pet_form,
                   changes=dict(slots=240, leaf_crown=(), drought_keep=(), seedling_wet="hard"), light_even=True, seed_rain=0.0)
    r = make(recipe(REP), g, lib=taxa(["pine", "birch"]), **(cfg | {"wet_rule": "weald"}))
    assert "water_depth" in r.forcing(range(1))


def test_birch_alone_uses_the_paired_fit_and_keeps_pine_and_rowan_unchanged():
    original, birch, paired = (_grown(rule) for rule in (None, "birch", "paired"))
    np.testing.assert_array_equal(birch["birch"], paired["birch"])
    for kind in ("pine", "rowan"):
        np.testing.assert_array_equal(birch[kind], original[kind])
    assert birch["birch"][1] != pytest.approx(original["birch"][1])


def test_steady_water_changes_only_pine_and_leaves_dry_growth_alone():
    paired, steady = (_grown(rule) for rule in ("paired", "steady"))
    for kind in ("birch", "rowan"):
        np.testing.assert_array_equal(steady[kind], paired[kind])
    np.testing.assert_allclose(steady["pine"] / steady["pine"][-1], [0.2, 0.711, 1, 1, 1], atol=1e-5)
    assert steady["pine"][-1] == pytest.approx(paired["pine"][-1])


def test_sown_pine_holds_at_the_surface_rate_then_recovers_by_35_cm():
    paired, sown = (_grown(rule) for rule in ("paired", "sown"))
    for kind in ("birch", "rowan"):
        np.testing.assert_array_equal(sown[kind], paired[kind])
    np.testing.assert_allclose(sown["pine"] / paired["pine"][-1], [0.2, 0.2, 1, 1, 1], atol=1e-5)
    import jax.numpy as jnp

    share = rates.seedling_wet(jnp.array([0.13, 0.24]), rates.SEEDLING_WET["pine_sown"])
    np.testing.assert_allclose(share, [0.2, 0.6], atol=1e-6)


def test_sown_pine_alone_keeps_other_kinds_on_preset_growth():
    preset, single, both = (_grown(rule) for rule in (None, "sown_pine", "sown"))
    np.testing.assert_array_equal(single["pine"], both["pine"])
    for kind in ("birch", "rowan"):
        np.testing.assert_array_equal(single[kind], preset[kind])
