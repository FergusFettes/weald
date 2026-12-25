"""Invariants: properties that must hold exactly."""

from __future__ import annotations

import tempfile
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from ..core.model import RAW
from ..core.spatial import tile
from ..ground.contract import SITE_CLASSES
from ..ground.synthetic import SyntheticGround
from ..run.null import run_null
from ..run.runner import load_state
from .common import Collector, Result, gradient_sites, runner, timer
from .patterns import gradient_targets
from .harness import score

S = RAW.index("stems")


def _founders(run, st, rng_seed=0, k=6):
    """A few stems of every taxon in k random cells, so spatial runs have seed sources."""
    r = np.random.default_rng(rng_seed)
    lead = st["frac"].shape[:-1]
    cells = [tuple(r.integers(0, s) for s in lead) for _ in range(k)]
    st = {kk: np.array(v) for kk, v in st.items()}
    if run.cfg.representation == "bins":
        for c in cells:
            st["n"][c + (1, slice(None), 12)] = 2
    else:
        for c in cells:
            T = run.model.T
            st["h"][c + (1, slice(0, T))] = 20.0
            st["n"][c + (1, slice(0, T))] = 1.0
            st["tx"][c + (1, slice(0, T))] = np.arange(T)
    return {kk: jnp.asarray(v) for kk, v in st.items()}


def do_nothing(col: Collector, quick=False):
    sites, _ = gradient_sites(quick)
    g = SyntheticGround.sites(sites, patches=1)
    with timer() as t:
        df = run_null(g, range(200), ["birch", "oak", "beech"])
        _, s = score(df, gradient_targets(sites))
    col.add(
        Result("invariant", "do_nothing", "null model", "score", s["score"], 0, 0, s["score"] == 0,
               runtime_s=t["s"], note=f"{s['n_targets']} pattern targets; huber {s['huber']}")
    )


def ledger(col: Collector, quick=False):
    """Stems change only by recruits and deaths, also while ground changes class."""
    n = 8 if quick else 16
    years = 60 if quick else 150

    def schedule(y):
        f = np.zeros((n, n, len(SITE_CLASSES)))
        wet = np.clip((y - 20) / 100.0, 0, 0.9) * (np.arange(n)[None, :] / (n - 1))
        f[..., 0] = 0.5 * (1 - wet)
        f[..., 1] = 0.5 * (1 - wet)
        f[..., 2] = wet * 0.7
        f[..., 3] = wet * 0.3
        return f

    g = SyntheticGround.landform("flat", n=n, fraction_schedule=schedule)
    g.fraction_schedule = schedule
    try:
        runner("individuals", g, seed_rain=1.0, observe="domain").run(range(years), seed=3)
        refused = False
    except ValueError:
        refused = True
    col.add(Result("invariant", "stem_ledger", "individuals whole", "refuses ground that changes class", float(refused), 1, 0,
                   refused, note="single trees do not move with ground that changes class"))
    for rep, number in (("bins", "whole"), ("bins", "expected")):
        with timer() as t:
            run = runner(rep, g, seed_rain=1.0, observe="domain", number=number)
            _, raw, _ = run.run(range(years), seed=3)
        col.watch(raw)
        tot = raw[..., S].sum(-1)
        rec = raw[..., RAW.index("recruits")].sum(-1)
        dead = raw[..., RAW.index("deaths")].sum(-1)
        resid = np.abs(tot[1:] - (tot[:-1] - dead[1:] + rec[1:]))
        err = float(resid.max() / max(tot.max(), 1))
        tol = 0.0 if number == "whole" else 1e-12
        note = "class fractions change every year"
        col.add(Result("invariant", "stem_ledger", f"{rep} {number}", "max rel residual", err, 0, tol,
                       err <= tol, runtime_s=t["s"], note=note))

    # Transfer alone: one change of class, stems before and after.
    for number in ("whole", "expected"):
        run = runner("bins", g, number=number)
        st = run.init_state(0)
        r = np.random.default_rng(1)
        nst = r.integers(0, 20, st["n"].shape).astype(float) * (np.asarray(st["frac"])[..., None, None] > 0)
        st = st | {"n": jnp.asarray(nst)}
        new = schedule(120)
        out = run.model.transfer(st, jnp.asarray(new), run.gcell, jnp.uint32(5), 120)
        before, after = float(nst.sum()), float(np.asarray(out["n"]).sum())
        moved_area = float(np.abs(new - np.asarray(st["frac"])).sum() / 2)
        err = abs(after - before) / before
        tol = 0.0 if number == "whole" else 1e-12
        col.add(Result("invariant", "class_change_conserves_stems", f"bins {number}", "rel change", err, 0, tol,
                       err <= tol, note=f"{moved_area:.1f} cell-areas change class; negative stems: {bool((np.asarray(out['n']) < 0).any())}"))


def tiled(col: Collector, quick=False):
    n = 32 if quick else 64
    years = 30 if quick else 80
    cases = [("bins", "closed", "round"), ("bins", "wrapped", "round"), ("bins", "wrapped", "binomial"),
             ("individuals", "wrapped", "round")]
    if quick:
        cases = cases[1:]
    for rep, edges, draws in cases:
        nn = {"round": n if rep == "bins" else n // 2, "binomial": n // 4}[draws]
        g = SyntheticGround.landform("catena", n=nn)
        kw = dict(dispersal="two_dt", edges=edges, draws=draws)
        with timer() as t:
            a = runner(rep, g, **kw)
            st = _founders(a, a.init_state())
            _, r1, _ = a.run(range(years), seed=4, state=st)
            b = runner(rep, g, tiles=(2, 2), **kw)
            st_t = {k: jnp.asarray(tile(np.asarray(v), 2, 2)) for k, v in st.items()}
            _, r2, _ = b.run(range(years), seed=4, state=st_t)
        col.watch(r1)
        diff = float(np.abs(r1 - r2).max())
        col.add(Result("invariant", "tiled_equals_untiled", f"{rep} {edges} {draws} {nn}x{nn} 2x2 tiles", "max abs diff",
                       diff, 0, 0, diff == 0, runtime_s=t["s"], note=f"{years} yr, 2Dt dispersal, stems {r1[-1, ..., S].sum():.0f}"))


def restart(col: Collector, quick=False):
    g = SyntheticGround.landform("valley", n=16)
    for rep in ("bins", "individuals"):
        with timer() as t, tempfile.TemporaryDirectory() as d:
            run = runner(rep, g, dispersal="two_dt", seed_rain=0.5)
            _, full, _ = run.run(range(60), seed=9, checkpoint=Path(d))
            st = run.load(Path(d) / "state_30.npz")
            _, tail, _ = run.run(range(30, 60), seed=9, state=st)
        diff = float(np.abs(full[30:] - tail).max())
        col.add(Result("invariant", "restart_reproduces", rep, "max abs diff", diff, 0, 0, diff == 0,
                       runtime_s=t["s"], note="checkpoint at year 30 of 60"))


def batching(col: Collector, quick=False):
    g = SyntheticGround.sites([{"t_mean": 9}, {"t_mean": 6, "precip": 500}], patches=4)
    for rep in ("bins", "individuals"):
        with timer() as t:
            run = runner(rep, g, seed_rain=1.0)
            seeds = [1, 2, 3]
            _, rb, _ = run.run_batch(range(50), seeds=seeds)
            solo = [run.run(range(50), seed=s)[1] for s in seeds]
            d_seed = max(float(np.abs(rb[i] - solo[i]).max()) for i in range(3))
            scales = np.array([0.5, 1.0, 2.0])
            P = {k: jnp.stack([v] * 3) for k, v in run.params.items()}
            P["d_max"] = P["d_max"] * jnp.asarray(scales)[:, None]
            _, rp, _ = run.run_batch(range(50), params=P)
            solo_p = []
            for i in range(3):
                p = {k: v[i] for k, v in P.items()}
                solo_p.append(run.run(range(50), seed=0, params=p)[1])
            d_par = max(float(np.abs(rp[i] - solo_p[i]).max()) for i in range(3))
        col.watch(rb)
        col.add(
            Result("invariant", "batch_equals_solo", f"{rep} seeds", "max abs diff", d_seed, 0, 0, d_seed == 0,
                   runtime_s=t["s"] / 2),
            Result("invariant", "batch_equals_solo", f"{rep} params (d_max x 0.5, 1, 2)", "max abs diff", d_par, 0, 0,
                   d_par == 0, runtime_s=t["s"] / 2),
        )


def no_negative(col: Collector):
    col.add(Result("invariant", "no_negative_densities", "all runs in this suite and the agreement suite",
                   "min stems", col.min_stems, 0, 0, col.min_stems >= 0))


SUITE = (do_nothing, ledger, tiled, restart, batching)


def run_all(col: Collector, quick=False):
    for f in SUITE:
        try:
            f(col, quick)
        except Exception as e:  # report, never hide
            col.add(Result("invariant", f.__name__, "-", "-", None, status="failed", note=repr(e)[:300]))
