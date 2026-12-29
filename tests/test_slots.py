import jax.numpy as jnp
import numpy as np
import pytest

from weald.bench.common import make, recipe, runner, taxa
from weald.core import rng
from weald.ground.synthetic import SyntheticGround
from weald.run.boxes import REP, boxes
from weald.run.runner import RAW


def test_slot_keys():
    ch = jnp.array([13, 13], dtype=jnp.uint32)
    cls = jnp.array([[0], [1]])
    small = rng.element_hash(ch, (2, 768))
    reference = rng.element_hash(ch, (2, 3072), slots=False)
    assert np.array_equal(reference, rng.element_hash(ch, (2, 3072)))
    for width in (768, 4096):
        dense = rng.element_hash(ch, (2, width))
        compact = rng.element_hash_cls(ch, cls, (width,))
        assert np.array_equal(small, dense[..., :768])
        assert np.array_equal(compact[:, 0], dense[0])
        assert np.unique(dense[0]).size == 2 * width


def wood(fit, pool=None, patches=1, compact=True):
    g = SyntheticGround.sites([dict(wetness=0.5)], patches=patches)
    plain = g.forcing

    def forcing(years):
        f = plain(years)
        gust = np.array([65.0 if y % 5 == 0 else 0.0 for y in years])[:, None, None]
        return f | dict(dams=np.full_like(f["t_cold"], 12.0), gyc_share=np.ones_like(f["t_cold"]),
                        water_depth=np.full(f["site_fraction"].shape + (12,), 0.2),
                        gust=np.broadcast_to(gust, (len(years),) + g.grid.shape))

    g.forcing = forcing
    cfg, _ = boxes(young_end="low", seedling_end="hill", bog="thin", drought_slopes=g.pet_form,
                   changes=dict(slots=3072, leaf_crown=(), drought_keep=()), light_even=True,
                   seed_rain=1.0, fit_slots=fit, live_pool=pool, chunk=50, compact=compact)
    return make(recipe(REP), g, lib=taxa(["pine", "birch"]), **cfg)


def test_boxes_slots_and_storms():
    fixed = {}
    for fit, pool in [(False, None), (True, None), (True, 0.5)]:
        r = wood(fit, pool)
        st = r.init_state()
        for k, v in dict(n=1., h=12.).items():
            st[k] = st[k].at[..., 1, :692].set(v)
            st[k] = st[k].at[..., 2, :50].set(v)
        for seed in (1, 2, 3):
            _, raw, _ = r.run(range(50), state=st, seed=seed)
            assert r._slots_run == ([768] if fit else [])
            if not fit:
                fixed[seed] = raw
                assert raw[..., RAW.index("felled")].sum() > 0
            else:
                assert np.array_equal(raw, fixed[seed])


def test_retry_on_a_full_middle_year_in_one_batch_member():
    r = wood(True, compact=False)
    r.frames = True

    def step(state, f, year, params, seed, gcell):
        # A pulse of 400 trees in just one class, gone again by the last frame.
        n = state["n"]
        pulse = (year == 1) & (seed == 2) & (jnp.arange(n.shape[-1]) < 400)
        n = n.at[..., 1, :].set(pulse.astype(n.dtype))
        count = n.sum()
        return state | {"n": n, "h": state["h"] + 1}, (count, count)

    r.model.step = step
    state, raw, _ = r.run_batch(range(3), seeds=[1, 2])
    assert r._slots_run == [192, 384, 768]
    np.testing.assert_allclose(raw, [[0, 0], [400 / 3, 0]])
    assert state["h"].shape[-1] == 3072
    assert np.all(state["h"][..., :768] == 3)


@pytest.mark.parametrize("rep, options", [("bins", {}), ("individuals", {"cohort_sizes": 20})])
def test_fit_slots_warns_for_grouped_trees(rep, options):
    ground = SyntheticGround.sites([dict(wetness=0.5)])
    with pytest.warns(UserWarning, match="fit_slots is ignored"):
        runner(rep, ground, lib=taxa(["pine"]), fit_slots=True, **options)
