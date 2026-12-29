"""Building #29. True reduced-taxon functional types (T = K) on synthetic ground.

Collapse all 15 british15 populations into K functional types (K = 15 down to 1)
by multi-trait Ward clustering or three-shock response clustering (learned on
archived joint_drought seeds 16-21). Conserve total outside seed supply,
initial crown area and initial mature seed crop at age-100 collapse, and
per-species establishment multiplicity. Test bare-ground succession, grown-start
quiet/drought/browsing/beech-removal recovery, gross basal area productivity,
flag shocks a pooled model cannot express, and measure warm post-compilation
speed on both the 9-patch strip and a 32x32 two_dt spatial tile.

Usage:
    uv run python experiments/pooled_types.py pilot
    uv run python experiments/pooled_types.py grow
    uv run python experiments/pooled_types.py tell experiments/pooled_types.npz
"""
import os
import sys
from itertools import combinations
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from joint_drought import schedule
from joint_gain import increment
from kinds import PROBES, SITES, census, stands
from seed_pools import ring

from weald.bench.common import runner
from weald.core import rng as weald_rng
from weald.core.spatial import kernels
from weald.ground.contract import DEFAULT_CLASSES, Grid
from weald.ground.synthetic import SyntheticGround
from weald.processes import browse, rates
from weald.taxa.library import Library, load

SCORING_SEEDS = (37, 38, 39, 40, 41, 42)
PILOT_SEED = 36
TILE_KS = (15, 11, 8, 6, 4, 2, 1)
TILE_SIDE = 32
TILE_YEARS = 20
TILE_REPEATS = 5


def ward_partitions(features):
    """Agglomerative Ward clustering from K=n down to K=1; first tie in index order."""
    n = len(features)
    groups = [[i] for i in range(n)]
    out = [[list(g) for g in groups]]
    while len(groups) > 1:
        centres = [features[g].mean(0) for g in groups]

        def cost(pair, c=centres, gs=groups):
            i, j = pair
            return ((c[i] - c[j])**2).sum() / (1 / len(gs[i]) + 1 / len(gs[j]))

        i, j = min(combinations(range(len(groups)), 2), key=cost)
        groups[i] = sorted(groups[i] + groups.pop(j))
        out.append([list(g) for g in groups])
    return out


def trait_features(r_full, lib):
    """Standardised active functional traits of the forclim-like bins model."""
    p = r_full.params
    raw = [
        np.asarray(p["h_max"], float),
        np.asarray(p["d_max"], float),
        np.asarray(p["kg_g1"], float),
        lib.value("shade_tol"),
        np.asarray(p["kla94"], float),
        np.asarray(p["kly94"], float),
        np.asarray(p["kdrtol"], float),
        np.asarray(p["kddmin94"], float),
        np.asarray(p["tcmin_est"], float),
        np.asarray(p["tcmin_surv"], float),
        np.minimum(np.asarray(p["tcmax_est"], float), 15.0),
        np.asarray(p["mort_bg"], float),
        np.asarray(p["h_mat"], float),
        np.asarray(p["ca_coef"], float),
        np.asarray(p["fol94_a1"], float),
        np.asarray(p["fol94_a2"], float),
        np.asarray(p["fol_c2"], float),
        np.log(np.asarray(p["seed_m2"], float)),
        np.log(np.asarray(p["disp_m"], float)),
    ]
    return np.column_stack([(v - v.mean()) / v.std() for v in raw])


def response_features(archive_path=None):
    """36 shock-response features from archived full runs (seeds 16-21, joint_drought.npz)."""
    path = Path(archive_path) if archive_path else Path(__file__).with_name("joint_drought.npz")
    with np.load(path) as z:
        v = z["values"][0]  # (6 seeds, 10 readings, 3 climates, 15 kinds, 2 measures)
    # Readings: 1..2 quiet, 3..4 browse, 5..6 remove, 8..9 drought.
    quiet = v[:, 1:3]
    base = quiet.sum(-2).mean(0)
    assert (base > 0).all()
    effs = [(v[:, i:i + 2] - quiet).mean(0) / base[..., None, :] for i in (3, 5, 8)]
    return np.moveaxis(np.array(effs), -2, 0).reshape(v.shape[-2], -1)


def partitions(r_full, lib, archive_path=None):
    """Return 29 partitions: full (K=15), 14 trait (K=14..1), 14 response (K=14..1)."""
    t_parts = ward_partitions(trait_features(r_full, lib))
    r_parts = ward_partitions(response_features(archive_path))
    return [t_parts[0], *t_parts[1:], *r_parts[1:]]


def group_ids(groups, n=15):
    """Map each full taxon index 0..n-1 to its group index 0..K-1."""
    out = np.full(n, -1, dtype=np.int32)
    for gi, grp in enumerate(groups):
        out[grp] = gi
    assert (out >= 0).all()
    return out


def make_library(r_full, groups):
    """Build a K-taxon Library from post-yew_measured traits of r_full."""
    tr_full = r_full.model.traits
    taxa = {}
    for gi, grp in enumerate(groups):
        traits = {}
        for k in rates.BOUND_TRAITS:
            val = float(np.asarray(tr_full[k], float)[grp].mean())
            traits[k] = {"value": val, "unit": "", "src": "pooled", "method": "derived"}
        for k in rates.OPTIONAL_TRAITS:
            if k == "kg_peak_obs" and len(grp) > 1:
                continue  # yew's observed peak must not overwrite a mixed group's kg_g1
            arr = np.asarray(tr_full[k], float)[grp]
            if np.isnan(arr).all():
                continue
            traits[k] = {"value": float(np.nanmean(arr)), "unit": "", "src": "pooled", "method": "derived"}
        taxa[f"g{gi}"] = traits
    return Library(f"pooled_{len(groups)}", taxa)


def pooled_params(r_full, r_k, groups):
    """Base parameter dictionary for K functional types (exact mean of derived params)."""
    p = dict(r_k.params)
    for key in ("kg_g1", "ca_coef", "h_mat", "seed_m2"):
        vals = np.asarray(r_full.params[key], float)
        p[key] = jnp.asarray([vals[grp].mean() for grp in groups], dtype=p[key].dtype)
    return p


def build_strip_runner(r_full, groups, paths_full, *, number="whole"):
    """Build a 3-climate x 3-patch periodic strip runner for K functional types."""
    lib_k = make_library(r_full, groups)
    K = len(groups)
    mult = np.array([len(g) for g in groups], float)
    inv_m = 1.0 / mult
    paths_g = jnp.asarray(np.stack([paths_full[grp].mean(0) for grp in groups], axis=0))

    moist = next(c for c in DEFAULT_CLASSES if c.name == "moist")
    climate = {key: np.array([PROBES[s][key] for s in SITES])[:, None]
               for key in ("t_mean", "precip")}
    g = SyntheticGround(Grid(len(SITES), 3, 30.), classes=(moist,),
                        t_amp=6., soil_depth=1., **climate)
    orig_forcing = g.forcing

    # Conserve total outside seed supply (15 * SEED_HALF), divided by mult before
    # saturation while est_scale = mult preserves per-species recruitment capacity.
    rain_raw = mult * rates.SEED_HALF
    rain_eff = rain_raw * inv_m  # == SEED_HALF per group, matching m_g identical taxa

    def forcing(years):
        y = np.asarray(years)
        f = orig_forcing(years)
        active = (y < 100)[:, None, None, None]
        seed_in = np.broadcast_to(rain_eff[None, None, None, :], (len(y), *g.grid.shape, K)) * active
        est_scale = np.broadcast_to(mult[None, None, None, None, :], (len(y), *g.grid.shape, 1, K))
        return f | {"seed_in": seed_in, "est_scale": est_scale}

    g.forcing = forcing
    r = runner("bins", g, lib=lib_k, dispersal="none", seed_rain=0., disturbance="none",
               establishment="forclim1994_seeded", number=number, n_bins=40,
               compact=False, yew_measured=False)
    r.gcell = jnp.broadcast_to(r.gcell[:1], r.gcell.shape)
    r.params = pooled_params(r_full, r, groups)

    # Keep each group's RNG draws keyed to its canonical full-model taxon index
    # (first member in library order) so unmerged taxa keep exact paired streams
    # even when earlier taxa merge and shorten the taxon axis.
    slot_ids = jnp.asarray([grp[0] for grp in groups], dtype=jnp.uint32)
    orig_eh = r.model._eh

    def paired_eh(ch, inner, cls, *, slots=False):
        assert cls is None and r.model.C == 1
        if inner == (K, r.cfg.n_bins):
            e = (slot_ids[:, None] * jnp.uint32(r.cfg.n_bins)
                 + jnp.arange(r.cfg.n_bins, dtype=jnp.uint32))[None, :, :]
        elif inner == (K,):
            e = slot_ids[None, :]
        else:
            return orig_eh(ch, inner, cls, slots=slots)
        c = ch.reshape(ch.shape + (1,) * (1 + len(inner)))
        return weald_rng._fmix(c ^ weald_rng._fmix(e * jnp.uint32(weald_rng.GOLD) + jnp.uint32(0x165667B1)))

    r.model._eh = paired_eh

    # Periodic 3-cell ring dispersal of annual crops, scaled by 1/m_g for per-species saturation.
    orig_pa = r.model.phase_a
    inv_m_j = jnp.asarray(inv_m)

    def travel(state, f, p, *args, **kw):
        st, crop, *rest = orig_pa(state, f, p, *args, **kw)
        landed = jnp.einsum("...ict,tij->...jct", crop, paths_g)
        return st, landed * inv_m_j, *rest

    r.model.phase_a = travel
    attach_meter(r)
    return r, mult


def attach_meter(r):
    """Count gross basal area gained (m²/ha) across diameter bins per call to r.run."""
    m = r.model
    assert m.dbh_bins and not m.mean_bins
    advect, step, run = m._advect, m.step, r.run
    r.gains = []

    def measured(state, *args):
        if "gain" not in state:
            return step(state, *args)
        changes = []

        def counted(n, *a, **kw):
            res = advect(n, *a, **kw)
            changes.append(increment(n, res[0], m.d_bins))
            return res

        m._advect = counted
        try:
            end, obs = step({k: v for k, v in state.items() if k != "gain"}, *args)
        finally:
            m._advect = advect
        gain, = changes
        return end | {"gain": state["gain"] + gain}, obs

    def read(years, *, state, **kw):
        zero = jnp.zeros((r.grid.shape[0], m.T), dtype=state["n"].dtype)
        end, raw, area = run(years, state=state | {"gain": zero}, **kw)
        r.gains.append(np.asarray(end.pop("gain")) * 1e4 / (r.grid.shape[1] * 30**2))
        return end, raw, area

    m.step, r.run = measured, read


def collapse_state(state_full, r_full, r_k, groups):
    """Collapse a 15-taxon grown state to K functional types.

    Conserves exact stems and basal area in every bin and patch, total initial
    crown area across the domain, and total initial mature seed potential.
    Returns (state_k, params_k, crown_rel_err, seed_rel_err, per_site_crown_err).
    """
    n_f = np.asarray(state_full["n"], float)
    h_f = np.asarray(state_full["h"], float)
    s_f = np.asarray(state_full["slow"], float)
    d_bins = np.asarray(r_full.model.d_bins, float)
    d15 = d_bins ** 1.5
    ca_f = np.asarray(r_full.params["ca_coef"], float)
    hmat_f = np.asarray(r_full.params["h_mat"], float)
    seed_f = np.asarray(r_full.params["seed_m2"], float)
    hmax_k = np.asarray(r_k.params["h_max"], float)
    hmat_k = np.asarray(r_k.params["h_mat"], float)

    K = len(groups)
    n_k = np.zeros((*n_f.shape[:-2], K, n_f.shape[-1]), float)
    h_k = np.zeros_like(n_k)
    s_k = np.zeros((*n_k.shape, s_f.shape[-1]), float)
    ca_k = np.zeros(K, float)
    seed_k = np.zeros(K, float)

    for gi, grp in enumerate(groups):
        ng = n_f[..., grp, :].sum(-2)
        hg = np.divide((n_f[..., grp, :] * h_f[..., grp, :]).sum(-2), ng,
                       out=np.zeros_like(ng), where=ng > 0)
        # Keep collapsed heights strictly below group h_max so rates.dbh stays finite.
        hg = np.where(ng > 0, np.minimum(hg, hmax_k[gi] - 1e-3), 0.0)
        sg = np.divide((n_f[..., grp, :, None] * s_f[..., grp, :, :]).sum(-3), ng[..., None],
                       out=np.zeros((*ng.shape, s_f.shape[-1])), where=ng[..., None] > 0)
        n_k[..., gi, :], h_k[..., gi, :], s_k[..., gi, :, :] = ng, hg, sg

        # Total initial crown area conservation for group gi.
        basis_t = (n_f[..., grp, :] * d15).sum((0, 1, 2, 4))
        ca_tot = (basis_t * ca_f[grp]).sum()
        ca_k[gi] = ca_tot / basis_t.sum() if basis_t.sum() > 0 else ca_f[grp].mean()

        # Total initial mature seed supply conservation for group gi.
        mat_f = h_f[..., grp, :] >= hmat_f[grp, None]
        crop_f = (n_f[..., grp, :] * mat_f * ca_f[grp, None] * d15 * seed_f[grp, None]).sum()
        mat_ca_k = (ng * (hg >= hmat_k[gi]) * ca_k[gi] * d15).sum()
        seed_k[gi] = crop_f / mat_ca_k if (mat_ca_k > 0 and crop_f > 0) else seed_f[grp].mean()

    # Check conservation diagnostics.
    tot_ca_f = (n_f * ca_f[:, None] * d15).sum()
    tot_ca_k = (n_k * ca_k[:, None] * d15).sum()
    crown_rel = abs(tot_ca_k - tot_ca_f) / max(tot_ca_f, 1e-12)
    site_ca_f = (n_f * ca_f[:, None] * d15).sum((1, 2, 3, 4))
    site_ca_k = (n_k * ca_k[:, None] * d15).sum((1, 2, 3, 4))
    site_crown_err = float(np.max(np.abs(site_ca_k - site_ca_f) / np.maximum(site_ca_f, 1e-12)))

    tot_crop_f = (n_f * (h_f >= hmat_f[:, None]) * ca_f[:, None] * d15 * seed_f[:, None]).sum()
    tot_crop_k = (n_k * (h_k >= hmat_k[:, None]) * ca_k[:, None] * d15 * seed_k[:, None]).sum()
    seed_rel = abs(tot_crop_k - tot_crop_f) / max(tot_crop_f, 1e-12)

    state_k = state_full | {"n": jnp.asarray(n_k), "h": jnp.asarray(h_k), "slow": jnp.asarray(s_k)}
    params_k = r_k.params | {"ca_coef": jnp.asarray(ca_k), "seed_m2": jnp.asarray(seed_k)}
    return state_k, params_k, float(crown_rel), float(seed_rel), site_crown_err


def remove_group(state, g_idx):
    """Zero out group g_idx in bins state."""
    assert set(state) <= {"n", "h", "slow", "soil", "frac"}
    return state | {k: state[k].at[:, :, :, g_idx].set(0)
                    for k in ("n", "slow", "h") if k in state}


def run_forks(r, state_100, history_100, seed, params, g_beech):
    """Run quiet (+3, +30, +200), browse (+3, +30), remove (+3, +30) and drought (+3, +30)."""
    orig_forcing = r.ground.forcing
    orig_climate = r.ground._climate

    def bitten(years):
        f = orig_forcing(years)
        eff = browse.effect(np.full((*f["seed_in"].shape[:-1], 1, r.model.T), .75))
        return f | eff | {"est_scale": f["est_scale"] * eff["est_scale"]}

    r.gains.clear()
    readings = [census(r, state_100)]
    try:
        for event in ("quiet", "browse", "remove"):
            r.take_hist(history_100)
            start = remove_group(state_100, g_beech) if event == "remove" else state_100
            r.ground.forcing = bitten if event == "browse" else orig_forcing
            end, _, _ = r.run(range(100, 103), seed=seed, state=start, params=params)
            r.ground.forcing = orig_forcing
            later, _, _ = r.run(range(103, 130), seed=seed, state=end, params=params)
            readings.extend([census(r, end), census(r, later)])
        r.take_hist(history_100)
        late, _, _ = r.run(range(100, 300), seed=seed, state=state_100, params=params)
        readings.append(census(r, late))

        r.take_hist(history_100)
        r.ground._climate = schedule(orig_climate)
        d_end, _, _ = r.run(range(100, 103), seed=seed, state=state_100, params=params)
        d_later, _, _ = r.run(range(103, 130), seed=seed, state=d_end, params=params)
        readings.extend([census(r, d_end), census(r, d_later)])
    finally:
        r.ground.forcing = orig_forcing
        r.ground._climate = orig_climate
        r.take_hist(history_100)

    return readings, np.stack(r.gains)  # 10 censuses, 9 gain intervals


def run_bare(r, seed, params):
    """Grow from bare ground: 0->100 (outside seed on) then 100->300 (local dispersal only)."""
    r.gains.clear()
    r.take_hist({})
    s100, _, _ = r.run(range(100), seed=seed, state=r.init_state(), params=params)
    c100 = census(r, s100)
    s300, _, _ = r.run(range(100, 300), seed=seed, state=s100, params=params)
    c300 = census(r, s300)
    return [c100, c300], np.stack(r.gains)  # 2 censuses, 2 gain intervals


def pad_groups(arr, n=15):
    """Pad taxon axis of shape (..., K, ...) to n=15 with zeros."""
    k = arr.shape[-2]
    if k == n:
        return arr
    pad = [(0, 0)] * arr.ndim
    pad[-2] = (0, n - k)
    return np.pad(arr, pad)


def tile_benchmark(r_full, t_parts, pilot=False):
    """Warm post-compilation throughput on a spatial tile with two_dt dispersal."""
    ks = (15, 4) if pilot else TILE_KS
    side = 8 if pilot else TILE_SIDE
    years = 5 if pilot else TILE_YEARS
    repeats = 2 if pilot else TILE_REPEATS
    moist = next(c for c in DEFAULT_CLASSES if c.name == "moist")

    runners = {}
    for k in ks:
        grp = t_parts[15 - k]
        lib_k = make_library(r_full, grp)
        g = SyntheticGround(Grid(side, side, 30.), classes=(moist,),
                            t_mean=9., precip=850., t_amp=6., soil_depth=1.)
        r = runner("bins", g, lib=lib_k, dispersal="two_dt", seed_rain=rates.SEED_HALF,
                   disturbance="none", establishment="forclim1994_seeded",
                   number="whole", n_bins=40, compact=False, yew_measured=False)
        r.params = pooled_params(r_full, r, grp)
        # Warm-up compile on both initial state and post-step state (matching timed dtype/weak_type).
        st0 = r.init_state()
        st1, _, _ = r.run(range(years), seed=1, state=st0)
        st2, _, _ = r.run(range(years, 2 * years), seed=1, state=st1)
        jax.block_until_ready(st2["n"])
        runners[k] = (r, st1)

    times = np.zeros((len(ks), repeats), float)
    rng = np.random.default_rng(290)
    for rep in range(repeats):
        order = rng.permutation(len(ks))
        for idx in order:
            k = ks[idx]
            r, st = runners[k]
            t0 = perf_counter()
            st_out, _, _ = r.run(range(years, 2 * years), seed=rep + 2, state=st)
            jax.block_until_ready(st_out["n"])
            times[idx, rep] = perf_counter() - t0
            print(f"tile K={k:2d} rep={rep} {side*side*years/times[idx, rep]:.0f} cell-yr/s ({times[idx, rep]:.3f}s)", flush=True)
    return np.array(ks, np.int32), times


def grow(pilot):
    lib = load("british15")
    beech_idx = lib.names.index("beech")
    r_ref = stands(lib, np.ones((1, 15), bool), 3, compact=False)
    k_full, _ = kernels("two_dt", r_ref.params["disp_m"], 30., 150.)
    paths_full = ring(k_full, 3)

    all_parts = partitions(r_ref, lib)
    assert len(all_parts) == 29
    arm_ids = [0, 7, 11, 25] if pilot else list(range(len(all_parts)))
    seeds = [PILOT_SEED] if pilot else list(SCORING_SEEDS)

    # Pre-build runners once per arm so each K compiles only once.
    arm_runners = {}
    for arm in arm_ids:
        r_k, mult = build_strip_runner(r_ref, all_parts[arm], paths_full)
        arm_runners[arm] = (r_k, mult)

    n_arms = len(arm_ids)
    n_seeds = len(seeds)
    # 12 readings: bare 100, bare 300, grown start 100, quiet +3/+30, browse +3/+30,
    # remove +3/+30, quiet +200, drought +3/+30.
    values = np.zeros((n_arms, n_seeds, 12, 3, 15, 2), float)
    gains = np.zeros((n_arms, n_seeds, 11, 3), float)
    times = np.zeros((n_arms, n_seeds), float)
    cons_err = np.zeros((n_arms, n_seeds, 3), float)  # crown_tot, seed_tot, crown_site_max

    r_full = arm_runners[0][0]
    for si, seed in enumerate(seeds):
        # Grow full 15-species stand to age 100 once per seed.
        r_full.take_hist({})
        r_full.gains.clear()
        state_100, _, _ = r_full.run(range(100), seed=seed, state=r_full.init_state())
        hist_100 = r_full.hist()

        order = np.arange(n_arms)
        np.random.default_rng(seed + 1000).shuffle(order)
        for pos in order:
            arm = arm_ids[pos]
            grp = all_parts[arm]
            r_k, _ = arm_runners[arm]
            g_beech = next(gi for gi, g in enumerate(grp) if beech_idx in g)
            st_k, p_k, c_err, s_err, sc_err = collapse_state(state_100, r_full, r_k, grp)
            assert c_err < 1e-11, f"crown conservation failed: {c_err}"
            cons_err[pos, si] = (c_err, s_err, sc_err)

            t0 = perf_counter()
            bare_c, bare_g = run_bare(r_k, seed, r_k.params)
            fork_c, fork_g = run_forks(r_k, st_k, hist_100, seed, p_k, g_beech)
            jax.block_until_ready(st_k["n"])
            times[pos, si] = perf_counter() - t0

            all_c = bare_c + fork_c
            for ri, c in enumerate(all_c):
                values[pos, si, ri] = pad_groups(c)
            gains[pos, si, :2] = bare_g.sum(-1)
            gains[pos, si, 2:] = fork_g.sum(-1)
            print(f"seed={seed} arm={arm:2d} K={len(grp):2d} t={times[pos, si]:.2f}s "
                  f"bare300_ba={all_c[1][:, :, 1].sum(-1).round(1)} "
                  f"drought30_ba={all_c[11][:, :, 1].sum(-1).round(1)}", flush=True)

    assert np.isfinite(values).all() and np.isfinite(gains).all()
    assert gains.min() >= 0

    tile_ks, tile_t = tile_benchmark(r_ref, all_parts[:15], pilot=pilot)
    if not pilot:
        gids = np.stack([group_ids(g) for g in all_parts])
        beech_solo = np.array([
            len(g[next(gi for gi, m in enumerate(g) if beech_idx in m)]) == 1
            for g in all_parts
        ], dtype=bool)
        np.savez_compressed(
            Path(os.getenv("SWARM_JOB_SUMMARY", ".")) / "pooled_types.npz",
            names=np.array(lib.names),
            seeds=np.array(seeds, np.int32),
            group_ids=gids,
            beech_solo=beech_solo,
            values=values,
            gains=gains,
            times=times,
            cons_err=cons_err,
            tile_ks=tile_ks,
            tile_times=tile_t,
            tile_side=np.int32(TILE_SIDE),
            tile_years=np.int32(TILE_YEARS),
        )


def coarsen_shares(full_area_by_kind, gids_arm, k):
    """Aggregate full 15-species trunk areas into the arm's k groups and return shares + empty."""
    # full_area_by_kind: (..., 15)
    out = np.zeros((*full_area_by_kind.shape[:-1], k), float)
    for t in range(15):
        out[..., gids_arm[t]] += full_area_by_kind[..., t]
    tot = out.sum(-1, keepdims=True)
    shares = np.divide(out, tot, out=np.zeros_like(out), where=tot > 0)
    return np.concatenate([shares, (tot == 0).astype(float)], axis=-1)


def score_archive(z):
    """Compute paired relative errors for stems, basal area, coarsened shares and productivity."""
    v = z["values"]       # (29, 6, 12, 3, 15, 2)
    gains = z["gains"]    # (29, 6, 11, 3)
    gids = z["group_ids"]  # (29, 15)

    # Check exact initial collapse match at reading 2 (grown start age 100).
    totals = v.sum(-2)  # (29, 6, 12, 3, 2)
    np.testing.assert_allclose(totals[:, :, 2], np.broadcast_to(totals[:1, :, 2], totals[:, :, 2].shape),
                               rtol=1e-12, atol=1e-12)

    # Construct 18 stock readings (raw + paired shock effects):
    # 0: bare 100, 1: bare 300, 2: grown start 100,
    # 3: quiet+3, 4: quiet+30, 5: browse+3, 6: browse+30,
    # 7: remove+3, 8: remove+30, 9: quiet+200, 10: drought+3, 11: drought+30,
    # 12..13: browse effect (+3,+30), 14..15: remove effect (+3,+30), 16..17: drought effect (+3,+30)
    q_s = totals[:, :, 3:5]
    stock_all = np.concatenate([
        totals,
        totals[:, :, 5:7] - q_s,
        totals[:, :, 7:9] - q_s,
        totals[:, :, 10:12] - q_s,
    ], axis=2)  # (29, 6, 18, 3, 2)
    delta_s = stock_all - stock_all[:1]
    base_s = stock_all[0].mean(0)  # (18, 3, 2)
    # Effect denominators are quiet stocks at +3, +30.
    base_s[12:14] = base_s[3:5]
    base_s[14:16] = base_s[3:5]
    base_s[16:18] = base_s[3:5]
    err_s = abs(delta_s).mean(1)
    ratio_s = np.divide(err_s, base_s, out=np.where(err_s > 0, np.inf, 0.0), where=base_s > 0)

    # Coarsened group trunk share distance (0.5 * L1) for each arm against its own grouping of full.
    share_err = np.zeros((29, 18, 3), float)
    for i in range(29):
        k = int(gids[i].max()) + 1
        full_sh = coarsen_shares(v[0, :, :, :, :, 1], gids[i], k)
        arm_area = v[i, :, :, :, :k, 1]
        tot = arm_area.sum(-1, keepdims=True)
        arm_sh = np.divide(arm_area, tot, out=np.zeros_like(arm_area), where=tot > 0)
        arm_sh = np.concatenate([arm_sh, (tot == 0).astype(float)], axis=-1)

        def with_eff(sh):
            q = sh[:, 3:5]
            return np.concatenate([sh, sh[:, 5:7] - q, sh[:, 7:9] - q, sh[:, 10:12] - q], axis=1)

        dist = np.abs(with_eff(arm_sh) - with_eff(full_sh)).sum(-1) / 2.0  # (6, 18, 3)
        share_err[i] = dist.mean(0)

    stock_err = np.concatenate([ratio_s, share_err[..., None]], axis=-1)  # (29, 18, 3, 3)

    # Productivity readings (aligned with stock_all indices):
    # gain raw intervals: 0=bare0-100, 1=bare100-300,
    # 2=q1-3, 3=q4-30, 4=b1-3, 5=b4-30, 6=r1-3, 7=r4-30, 8=q1-200, 9=d1-3, 10=d4-30
    cum = gains.copy()
    cum[:, :, 1] += cum[:, :, 0]  # bare 0-300
    for hi, lo in ((3, 2), (5, 4), (7, 6), (10, 9)):
        cum[:, :, hi] += cum[:, :, lo]
    q_g = cum[:, :, 2:4]
    # Align 17 gain readings (same as stock_all except no slot 2 "grown start"):
    # 0: bare0-100, 1: bare0-300, 2: q+3, 3: q+30, 4: b+3, 5: b+30,
    # 6: r+3, 7: r+30, 8: q+200, 9: d+3, 10: d+30,
    # 11..12: b eff, 13..14: r eff, 15..16: d eff
    gain_all = np.concatenate([
        cum,
        cum[:, :, 4:6] - q_g,
        cum[:, :, 6:8] - q_g,
        cum[:, :, 9:11] - q_g,
    ], axis=2)  # (29, 6, 17, 3)
    delta_g = gain_all - gain_all[:1]
    base_g = gain_all[0].mean(0)
    base_g[11:13] = base_g[2:4]
    base_g[13:15] = base_g[2:4]
    base_g[15:17] = base_g[2:4]
    err_g = abs(delta_g).mean(1)
    ratio_g = np.divide(err_g, base_g, out=np.where(err_g > 0, np.inf, 0.0), where=base_g > 0)
    return stock_err, ratio_g, stock_all, delta_s, gain_all, delta_g


def tell(path):
    with np.load(path) as z:
        names = z["names"]
        seeds = z["seeds"]
        gids = z["group_ids"]
        beech_solo = z["beech_solo"]
        times = z["times"]
        cons = z["cons_err"]
        tile_ks, tile_times = z["tile_ks"], z["tile_times"]
        tile_side, tile_years = int(z["tile_side"]), int(z["tile_years"])
        values_raw, gains_raw = z["values"], z["gains"]
        stock_err, gain_err, stock_all, delta_s, gain_all, delta_g = score_archive(z)

    # Check conservation diagnostics and 1-group equivalence across methods.
    print("Seeds:", seeds.tolist())
    print("Conservation max rel err (total crown, total seed, per-site crown):",
          cons[:, :, 0].max(), cons[:, :, 1].max(), cons[:, :, 2].max())
    np.testing.assert_allclose(values_raw[14], values_raw[-1], atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(gains_raw[14], gains_raw[-1], atol=1e-10, rtol=1e-10)

    # Report first merge K for key species (expressibility of targeted removal).
    print("\n=== Single-species expressibility (smallest K keeping species solo) ===")
    for method, start in (("trait", 1), ("response", 15)):
        ids = [0, *range(start, start + 14)]
        row = {}
        for sp in ("beech", "pine", "oak", "elm", "ash", "birch"):
            ti = list(names).index(sp)
            solo_ks = [15 - pos for pos, arm in enumerate(ids)
                       if (gids[arm] == gids[arm, ti]).sum() == 1]
            row[sp] = min(solo_ks)
        print(f"  {method:8s}:", row)

    # Question subsets (stock indices, gain indices, requires beech_solo)
    questions = [
        ("bare_100", [0], [0], False),
        ("bare_300", [0, 1], [0, 1], False),
        ("quiet_short", [3, 4], [2, 3], False),
        ("browse", [5, 6, 12, 13], [4, 5, 11, 12], False),
        ("drought", [10, 11, 16, 17], [9, 10, 15, 16], False),
        ("remove_proxy", [7, 8, 14, 15], [6, 7, 13, 14], False),
        ("remove_expr", [7, 8, 14, 15], [6, 7, 13, 14], True),
        ("quiet_200", [9], [8], False),
        ("all_short_expr", [3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17],
         [2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16], True),
        ("all_grown_expr", [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17],
         [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], True),
        ("everything", list(range(18)), list(range(17)), True),
    ]

    for method, start in (("trait", 1), ("response", 15)):
        ids = [0, *range(start, start + 14)]
        counts = np.arange(15, 0, -1)
        print(f"\n=== {method.upper()} (passing K <= 0.10) ===")
        for qname, scols, gcols, need_solo in questions:
            s_max = stock_err[ids][:, scols].max((1, 2, 3))
            g_max = gain_err[ids][:, gcols].max((1, 2))
            both = np.maximum(s_max, g_max)
            ok_solo = beech_solo[ids] if need_solo else np.ones(15, bool)
            ps = counts[(s_max <= .10) & ok_solo]
            pg = counts[(g_max <= .10) & ok_solo]
            pb = counts[(both <= .10) & ok_solo]
            smin = f"{ps.min():2d}({s_max[15-ps.min()]:.4f})" if len(ps) else "--"
            gmin = f"{pg.min():2d}({g_max[15-pg.min()]:.4f})" if len(pg) else "--"
            bmin = f"{pb.min():2d}({both[15-pb.min()]:.4f})" if len(pb) else "--"
            print(f"  {qname:15s}  stocks={smin:12s} gain={gmin:12s} both={bmin:12s} | pass_both={pb.tolist()}")

        print(f"\n  {method.upper()} error curve (K: bare300, quiet_short, browse, drought, remove_proxy, quiet_200; beech_solo):")
        for pos, arm in enumerate(ids):
            k = 15 - pos
            vals = []
            for scols, gcols in (([0, 1], [0, 1]), ([3, 4], [2, 3]), ([5, 6, 12, 13], [4, 5, 11, 12]),
                                 ([10, 11, 16, 17], [9, 10, 15, 16]), ([7, 8, 14, 15], [6, 7, 13, 14]),
                                 ([9], [8])):
                e = max(stock_err[arm, scols].max(), gain_err[arm, gcols].max())
                vals.append(f"{e:.4f}")
            print(f"    K={k:2d} (solo={int(beech_solo[arm])}): " + "  ".join(vals))

    # Leave-one-seed-out check on the smallest passing response counts (derived from scores, not hand-coded).
    resp_ids = [0, *range(15, 29)]
    print("\n=== Leave-one-seed-out (response smallest passing counts) ===")
    for qname, scols, gcols, need_solo in (
        ("all_short_expr", [3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17],
         [2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16], True),
        ("all_grown_expr", [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17],
         [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], True),
        ("quiet_short", [3, 4], [2, 3], False),
    ):
        both = np.maximum(stock_err[resp_ids][:, scols].max((1, 2, 3)),
                          gain_err[resp_ids][:, gcols].max((1, 2)))
        ok = (both <= .10) & (beech_solo[resp_ids] if need_solo else True)
        pos = np.flatnonzero(ok)[-1]
        arm = resp_ids[pos]
        k = 15 - pos
        k_arm = int(gids[arm].max()) + 1
        full_sh = coarsen_shares(values_raw[0, :, :, :, :, 1], gids[arm], k_arm)
        arm_area = values_raw[arm, :, :, :, :k_arm, 1]
        tot_a = arm_area.sum(-1, keepdims=True)
        arm_sh = np.concatenate([
            np.divide(arm_area, tot_a, out=np.zeros_like(arm_area), where=tot_a > 0),
            (tot_a == 0).astype(float),
        ], axis=-1)

        def with_eff(sh):
            q = sh[:, 3:5]
            return np.concatenate([sh, sh[:, 5:7] - q, sh[:, 7:9] - q, sh[:, 10:12] - q], axis=1)

        sh_dist = np.abs(with_eff(arm_sh) - with_eff(full_sh)).sum(-1) / 2.0
        loo = []
        for drop in range(len(seeds)):
            keep = [s for s in range(len(seeds)) if s != drop]
            bs = stock_all[0, keep].mean(0)
            bs[12:14] = bs[3:5]
            bs[14:16] = bs[3:5]
            bs[16:18] = bs[3:5]
            es = np.abs(delta_s[arm, keep]).mean(0)
            rs = np.divide(es, bs, out=np.where(es > 0, np.inf, 0.0), where=bs > 0)
            bg = gain_all[0, keep].mean(0)
            bg[11:13] = bg[2:4]
            bg[13:15] = bg[2:4]
            bg[15:17] = bg[2:4]
            eg = np.abs(delta_g[arm, keep]).mean(0)
            rg = np.divide(eg, bg, out=np.where(eg > 0, np.inf, 0.0), where=bg > 0)
            loo.append(float(max(rs[scols].max(), sh_dist[keep][:, scols].mean(0).max(), rg[gcols].max())))
        print(f"  {qname:15s} K={k:2d}: all6={both[pos]:.4f}, LOO=[{min(loo):.4f}, {max(loo):.4f}]")

    # Strip warm speed (omit first seed for compilation): 9 patches * 620 yr = 5580 patch-yr
    print(f"\n=== Post-compilation speed: 9-patch strip (5580 patch-yr, seeds {seeds[1]}-{seeds[-1]}) ===")
    for method, start in (("trait", 1), ("response", 15)):
        ids = [0, *range(start, start + 14)]
        rates_py = 9 * 620 / times[ids, 1:].mean(1)
        print(f"  {method:8s}:", {15 - i: int(round(r)) for i, r in enumerate(rates_py) if (15 - i) in TILE_KS})

    # Spatial tile warm speed
    print(f"\n=== Post-compilation speed: {tile_side}x{tile_side} two_dt tile ({tile_side**2*tile_years} cell-yr, {tile_times.shape[1]} shuffled repeats) ===")
    base_rate = tile_side**2 * tile_years / tile_times[0].mean()
    for k, row in zip(tile_ks, tile_times):
        rate = tile_side**2 * tile_years / row.mean()
        lo = tile_side**2 * tile_years / row.max()
        hi = tile_side**2 * tile_years / row.min()
        print(f"  K={int(k):2d}: {rate:8.0f} cell-yr/s (range {lo:.0f}-{hi:.0f}, {rate/base_rate:.2f}x vs K=15)")


if __name__ == "__main__":
    if sys.argv[1:] in (["pilot"], ["grow"]):
        grow(sys.argv[1] == "pilot")
    elif len(sys.argv) == 3 and sys.argv[1] == "tell":
        tell(sys.argv[2])
    else:
        sys.exit("pilot | grow | tell pooled_types.npz")
