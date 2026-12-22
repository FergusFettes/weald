"""The slow-growth count belongs to stems: empty bins hold none, and it moves with stems between bins."""

import jax.numpy as jnp
import numpy as np
import pytest

from weald.bench.common import preset, runner
from weald.ground.synthetic import SyntheticGround

DRY = {"t_mean": 13.0, "precip": 400.0, "soil_depth": 0.3}


@pytest.mark.parametrize("rep", ["bins", "individuals"])
def test_empty_years_leave_no_history(rep):
    run = runner(rep, SyntheticGround.sites([DRY], patches=2), seed_rain=0.0, number="expected"
                 if rep == "bins" else "whole", disturbance_interval=None)
    out = []
    for wait in (0, 10):
        st = run.init_state(0)
        if wait:
            st, _, _ = run.run(range(0, wait), state=st)
            assert float(np.asarray(st["slow"]).max()) == 0.0
        st, _ = run.plant(st, "oak", 800.0)
        st, _, _ = run.run(range(wait, wait + 3), state=st, seed=1)
        out.append(float(np.asarray(st["n"]).sum()))
    if rep == "bins":
        assert out[0] == pytest.approx(out[1])


def test_count_moves_with_stems():
    run = runner("bins", SyntheticGround.sites([{}]), number="expected", **preset("bins", "weald-height"))
    m = run.model
    K = m.cfg.n_bins
    n = jnp.zeros((1, 1, m.C, m.T, K)).at[0, 0, 1, 0, 3].set(10.0)
    slow = jnp.zeros(n.shape + (4,)).at[0, 0, 1, 0, 3, 2].set(1.0)
    g = jnp.full(n.shape, m.dh)  # every stem moves up one bin
    n2, slow2 = m._advect(n, g, jnp.zeros((1, 1), jnp.uint32), jnp.uint32(0), jnp.uint32(0), slow=slow)
    k = int(np.argmax(np.asarray(n2[0, 0, 1, 0])))
    assert k > 3 and np.allclose(np.asarray(slow2[0, 0, 1, 0, k]), [0, 0, 1, 0])
    assert float(np.asarray(n2).sum()) == pytest.approx(10.0)


def test_cohorts_keep_their_own_counts():
    """Stems 3 and 1 slow years old: a mean of 2 would put none under stress; half are."""
    run = runner("bins", SyntheticGround.sites([DRY], patches=1), seed_rain=0.0, number="expected",
                 disturbance_interval=None)
    st = run.init_state(0)
    st, _ = run.plant(st, "oak", 100.0)
    st, _, _ = run.run(range(0, 2), state=st)
    st, _ = run.plant(st, "oak", 100.0)
    st, _, _ = run.run(range(2, 3), state=st)
    n, s = np.asarray(st["n"]), np.asarray(st["slow"])
    stressed = (n * s[..., -1]).sum() / n.sum()
    assert 0.3 < stressed < 0.7


def test_full_stand_shares_slots_across_taxa():
    run = runner("individuals", SyntheticGround.sites([{}]))
    m = run.model
    st = run.init_state(0)
    st = st | {"n": jnp.zeros_like(st["n"]).at[..., 10:].set(1.0)}  # 10 free slots per stand
    rec = jnp.zeros(st["n"].shape[:-1] + (m.T,)).at[..., 0].set(100.0).at[..., m.T - 1].set(300.0)
    lead = st["n"].shape[:-1]
    rng = np.random.default_rng(0)
    for u in (0.0, 0.5, 0.99):
        _, placed = m._place(st, rec, jnp.full(lead, u), jnp.asarray(rng.uniform(size=lead + (m.T,))))
        first, last = np.asarray(placed[..., 0]), np.asarray(placed[..., m.T - 1])
        assert np.all(first + last == 10) and np.all((first >= 2) & (first <= 3))
    # four taxa with equal recruits for two slots: every pair can win
    st2 = st | {"n": jnp.zeros_like(st["n"]).at[..., 2:].set(1.0)}
    rec2 = jnp.zeros(lead + (m.T,)).at[..., :4].set(1.0)
    pairs = set()
    for k in range(200):
        _, placed = m._place(st2, rec2, jnp.full(lead, rng.uniform()), jnp.asarray(rng.uniform(size=lead + (m.T,))))
        pairs.add(tuple(np.flatnonzero(np.asarray(placed).reshape(-1, m.T)[0])))
    assert len(pairs) == 6


def test_transfer_carries_history():
    run = runner("bins", SyntheticGround.sites([{}]), number="expected")
    m = run.model
    st = run.init_state(0)
    frac = jnp.zeros_like(st["frac"]).at[..., 1].set(1.0)
    n = jnp.zeros_like(st["n"]).at[..., 1, 0, 5].set(10.0)
    slow = jnp.zeros_like(st["slow"]).at[..., 1, 0, 5, 3].set(1.0)
    st = st | {"frac": frac, "n": n, "slow": slow}
    new = m.transfer(st, jnp.zeros_like(frac).at[..., 2].set(1.0), jnp.zeros((1, 1), jnp.uint32), jnp.uint32(0), jnp.uint32(0))
    assert float(new["n"][0, 0, 2, 0, 5]) == pytest.approx(10.0)
    assert np.allclose(np.asarray(new["slow"][0, 0, 2, 0, 5]), [0, 0, 0, 1])
    assert float(np.asarray(new["slow"][0, 0, 1]).sum()) == 0.0


def test_whole_stem_deaths_do_not_favour_stressed_survivors():
    """Codex's case: two oak per bin, a quarter at 2 slow years; whole stems track expected numbers."""
    out = {}
    for mode in ("expected", "whole"):
        r = runner("bins", SyntheticGround.sites([DRY], patches=128), seed_rain=0.0, number=mode, disturbance_interval=None)
        s = r.plant(r.init_state(0), "oak", 2.0)[0]
        n = s["n"]
        s["slow"] = s["slow"].at[..., 0].set((n > 0) * 0.75).at[..., 2].set((n > 0) * 0.25)
        s = r.run(range(0, 1), state=s, seed=1)[0]
        a, z = np.asarray(s["n"]), np.asarray(s["slow"])
        out[mode] = (a.sum() / 128, (a * z[..., 3]).sum() / 128)
    assert out["whole"][0] == pytest.approx(out["expected"][0], rel=0.02)
    assert out["whole"][1] == pytest.approx(out["expected"][1], rel=0.05)


def test_hand_built_bins_state_counts_slow_years():
    """Stems written into n without a slow-year history are fresh, so stress still thins them."""
    from weald.bench.convergence import NEUTRAL, taxa

    g = SyntheticGround.sites([{}], patches=1, cell_m=30.0)
    run = runner("bins", g, lib=taxa(["beech"]), rec_kw={"off": NEUTRAL}, disturbance_interval=None, est_cap=0.0,
                 number="expected", mortality=("slow_growth_forclim",), n_bins=120)
    st = run.init_state()
    st = st | {"n": st["n"].at[..., 1, 0, 0].set(500.0)}
    s = run.run(range(80), state=st)[0]
    assert float(np.asarray(s["n"]).sum()) < 0.5 * 500
