"""Grouped trees (bins) warn when started from a closed wood, and stay quiet from bare ground or under individuals."""

import gc
import warnings

import jax.numpy as jnp
import numpy as np
import pytest

from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.run.national import National
from weald.run.runner import CLOSED_COVER
from weald.taxa.library import load


def _plant_cover(r, st, kind, cover, height=18.0, seed=1):
    p = r.model.live(r.params)
    t = r.lib.names.index(kind)
    pe0 = {k: jnp.asarray(np.asarray(v)[t]) for k, v in p.items()}
    ca = float(rates.crown_area(jnp.asarray(height), pe0))
    frac = np.asarray(st["frac"])
    if r.cfg.tiles:
        frac = np.asarray(r.ground.forcing(range(1))["site_fraction"][0])
    on = r.cfg.patch_m2 if r.cfg.patch_m2 is not None else frac * r.model.cell_area
    stems = np.where(frac > 0, cover * on / ca, 0.0)
    return r.plant(st, kind, stems, height, seed=seed, year=0)[0]


@pytest.mark.parametrize("kw,expect,forbid", [
    (dict(n_bins=10, bin_move="mean"), "overfill", "thin closed stands too heavily"),
    (dict(n_bins=40, bin_move="share"), "thin closed stands too heavily", "overfill"),
    (dict(growth_state="height", bin_axis="height", bin_flux="centre", canopy="weald", light_curve="weald"),
     "thin closed stands too heavily", "overfill"),
    (dict(n_bins=10, bin_move="mean", dtype="float32"), "overfill", "thin closed stands too heavily"),
])
def test_bins_warns_when_starting_from_closed_wood_and_not_on_continuation(kw, expect, forbid):
    g = SyntheticGround.sites([{}], patches=1, cell_m=100.0)
    r = runner("bins", g, lib=load("british15").subset(["pine"]), seed_rain=0.0, **kw)
    st = _plant_cover(r, r.init_state(0), "pine", 0.8)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        st, _, _ = r.run(range(0, 1), state=st, seed=1)
    closed = [w for w in caught if issubclass(w.category, UserWarning) and "closed wood" in str(w.message)]
    assert len(closed) == 1
    assert closed[0].filename == __file__
    msg = str(closed[0].message)
    assert "individuals" in msg
    assert expect in msg
    assert forbid not in msg
    # Continuing the same run does not repeat the warning
    with warnings.catch_warnings(record=True) as again:
        warnings.simplefilter("always")
        r.run(range(1, 2), state=st, seed=1)
    assert not [w for w in again if "closed wood" in str(w.message)]


def test_prepared_closed_state_warns_even_when_year_matches_prior_bare_run():
    g = SyntheticGround.sites([{}], patches=1, cell_m=100.0)
    r = runner("bins", g, lib=load("british15").subset(["pine"]), n_bins=40, bin_move="share", seed_rain=0.0)
    closed = _plant_cover(r, r.init_state(0), "pine", 0.8)
    # Run a separate bare simulation for years 0..9 on the same runner
    r.run(range(0, 10), seed=1)
    # Supplying the prepared closed state at year 10 must still warn
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r.run(range(10, 11), state=closed, seed=1)
    hit = [w for w in caught if issubclass(w.category, UserWarning) and "closed wood" in str(w.message)]
    assert len(hit) == 1
    assert hit[0].filename == __file__


def test_bins_silent_on_bare_sparse_and_saplings_and_individuals_silent_when_closed():
    g = SyntheticGround.sites([{}], patches=1, cell_m=100.0)
    lib = load("british15").subset(["pine"])
    r = runner("bins", g, lib=lib, n_bins=10, bin_move="mean", seed_rain=0.0)

    for label, st in (
        ("none", None),
        ("empty", r.init_state(0)),
        ("sparse", _plant_cover(r, r.init_state(0), "pine", CLOSED_COVER * 0.4)),
        ("saplings", r.plant(r.init_state(0), "pine", np.where(np.asarray(r.init_state(0)["frac"]) > 0, 2500.0, 0.0), 1.3)[0]),
    ):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            r.run(range(0, 1), state=st, seed=1)
        assert not [w for w in caught if "closed wood" in str(w.message)], label

    ri = runner("individuals", g, lib=lib, patch_m2=900.0, slots=1536, seed_rain=0.0)
    sti = _plant_cover(ri, ri.init_state(0), "pine", 1.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ri.run(range(0, 1), state=sti, seed=1)
    assert not [w for w in caught if "closed wood" in str(w.message)]


def test_continuation_from_bare_silent_but_new_runner_load_or_planting_warns(tmp_path):
    g = SyntheticGround.sites([{}], patches=1, cell_m=100.0)
    lib = load("british15").subset(["pine"])
    r1 = runner("bins", g, lib=lib, n_bins=10, bin_move="mean", seed_rain=5.0, disturbance="none")

    # Grow from bare to a closed canopy, then continue on the same runner: no warning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        st, raw, area = r1.run(range(0, 120), seed=1)
        cover = float(np.asarray(r1.export(raw[-1], area[-1])["crown_cover"]).max())
        assert cover >= CLOSED_COVER
        st, _, _ = r1.run(range(120, 122), state=st, seed=1)
        # Removing stems from the ongoing run via clear stays a continuation
        st_cleared, _ = r1.clear(st, 0.05, seed=1, year=122)
        st, _, _ = r1.run(range(122, 123), state=st_cleared, seed=1)
    assert not [w for w in caught if "closed wood" in str(w.message)]

    # Rewinding a grown closed state to year 0 on the same runner warns
    with pytest.warns(UserWarning, match="closed wood"):
        r1.run(range(0, 1), state=st, seed=1)

    # Starting a fresh bins runner from that saved closed state warns unless explicitly marked continuing
    path = tmp_path / "closed.npz"
    r1.save(st, path)
    r2 = runner("bins", g, lib=lib, n_bins=10, bin_move="mean", seed_rain=5.0, disturbance="none")
    loaded = r2.load(path)
    with pytest.warns(UserWarning, match="closed wood"):
        r2.run(range(123, 124), state=loaded, seed=1)
    with warnings.catch_warnings(record=True) as caught_cont:
        warnings.simplefilter("always")
        r2.run(range(123, 124), state=loaded, seed=1, continuing=True)
    assert not [w for w in caught_cont if "closed wood" in str(w.message)]

    # Planting a closed wood onto an open bare-start run and continuing warns
    r3 = runner("bins", g, lib=lib, n_bins=10, bin_move="mean", seed_rain=0.0)
    st3, _, _ = r3.run(range(0, 2), seed=1)
    st3 = _plant_cover(r3, st3, "pine", 0.9)
    with pytest.warns(UserWarning, match="closed wood"):
        r3.run(range(2, 3), state=st3, seed=1)

    # Weakref tracking does not retain the returned state once dropped
    del st, st_cleared, loaded, st3
    gc.collect()
    assert r1._last_state["n"]() is None


def test_tiled_bins_warns_when_closed():
    g = SyntheticGround.landform("flat", n=4, cell_m=100.0)
    r = runner("bins", g, lib=load("british15").subset(["pine"]), tiles=(2, 2), n_bins=10, bin_move="mean", seed_rain=0.0)
    st = _plant_cover(r, r.init_state(0), "pine", 0.9)
    with pytest.warns(UserWarning, match="closed wood"):
        r.run(range(0, 1), state=st, seed=1)


@pytest.mark.parametrize("state_copy", ["sync", "compact"])
def test_national_bare_start_and_resume_stay_quiet(tmp_path, state_copy):
    lib = load("british15").subset(["pine"])

    def mk(b):
        g = SyntheticGround.landform("flat", n=b.ny, cell_m=100.0)
        g.seed_add = np.zeros((b.ny, b.nx, 1), np.float32)
        g.seed_near = np.zeros((b.ny, b.nx, 1), np.float32)
        return runner("bins", g, lib=lib, n_bins=10, bin_move="mean", dispersal="two_dt", seed_rain=5.0, disturbance="none")

    land = np.ones((2, 2))
    nat = National(mk, 2, 2, 2, 2, land, cell_m=100.0, state_copy=state_copy)
    ckpt = tmp_path / f"nat_{state_copy}.pkl"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        nat.run(range(0, 120), period=60, checkpoint=ckpt, every=120)
        # Resume in a new National instance from the closed-canopy checkpoint
        nat2 = National(mk, 2, 2, 2, 2, land, cell_m=100.0, state_copy=state_copy)
        y0 = nat2.load(ckpt)
        assert y0 == 120
        nat2.run(range(y0, y0 + 10), period=10)
    assert not [w for w in caught if "closed wood" in str(w.message)]
