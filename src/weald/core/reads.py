"""Which traits a configured run reads, found from the traced program rather than declared by hand. A trait is
read if moving it moves a parameter the yearly step needs (dead-code elimination over the step's jaxpr, so a value
used only in a branch the config never takes is unread), or moves a constant the model builds from it (dispersal
kernels, Didion's lc mean) in a way that changes the pruned step. Storms and fires, applied between years, are
traced too when the config has them."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax._src.interpreters import partial_eval as pe

from .model import Model


def _programs(run, f=None):
    """(param keys, [fn(*param values)]) for the step and, by config, the between-year events. f: one year of what
    `run.forcing` gave. A run hands its own first year, for a ground whose years follow each other cannot be asked for
    another; without f the ground is asked for year 0."""
    m, keys = run.model, sorted(run.params)
    f = run.forcing(range(1)) if f is None else f
    frac = f["site_fraction"][0]
    st = m.init_state(frac.shape[:-1], frac)
    years, seed = jnp.arange(0, 1), jnp.asarray(0, jnp.uint32)
    out = [lambda *v: run._scan_impl(st, f, years, dict(zip(keys, v)), seed, run.gcell)]
    shape = run.grid.shape
    if "storm" in m.cfg.disturbance:
        g = jnp.full(shape, 30.0)
        out.append(lambda *v: m.blow(st, g, g, dict(zip(keys, v)), run.gcell, seed, seed))
    if "fire" in m.cfg.disturbance:
        share, kw = jnp.full(shape + (m.C,), 0.5), jnp.full(shape, 1000.0)
        out.append(lambda *v: m.burn(st, share, kw, dict(zip(keys, v)), run.gcell, seed, seed))
    return keys, out


def _pruned(fn, vals):
    """The program with dead code removed: (used param flags, its text, the constant arrays it still uses)."""
    closed = jax.make_jaxpr(fn)(*vals)
    nc = len(closed.consts)
    j = pe.convert_constvars_jaxpr(closed.jaxpr)
    j, used = pe.dce_jaxpr(j, [True] * len(j.outvars))
    consts = [np.asarray(c) for c, u in zip(closed.consts, used[:nc]) if u]
    return used[nc:], str(j), consts


def _trace(run, f=None):
    keys, fns = _programs(run, f)
    vals = [run.params[k] for k in keys]
    return keys, [_pruned(fn, vals) for fn in fns]


def live_params(run, f=None) -> set[str]:
    keys, traced = _trace(run, f)
    return {k for used, _, _ in traced for k, u in zip(keys, used) if u}


def _same(a, b) -> bool:
    return all(ta == tb and len(ca) == len(cb) and all(x.shape == y.shape and np.array_equal(x, y, equal_nan=True)
                                                       for x, y in zip(ca, cb))
               for (_, ta, ca), (_, tb, cb) in zip(a, b))


def _nudge(v):
    v = np.asarray(v, float)
    return np.where(np.isfinite(v), v * 1.07 + 0.013, v)


def trait_reads(run, traits: dict, only=None, f=None) -> dict[str, str]:
    """trait -> 'read' (through a live parameter) | 'built' (through a constant the step uses) | 'unread'.
    traits: the library's values as the model takes them, before the config's own edits; only: these traits;
    f: as in _programs."""
    m0, p0 = run.model, run.model.params0
    f = run.forcing(range(1)) if f is None else f
    keys, base = _trace(run, f)
    live = {k for used, _, _ in base for k, u in zip(keys, used) if u}
    out = {}
    for t, v in traits.items():
        if only is not None and t not in only:
            continue
        m = Model(m0.cfg, traits | {t: _nudge(v)}, m0.cell_m, m0.taxa, m0.classes)
        moved = {k for k in p0 if k in m.params0
                 and not np.array_equal(np.asarray(p0[k]), np.asarray(m.params0[k]), equal_nan=True)}
        if moved & live:
            out[t] = "read"
            continue
        run.model = m
        try:
            _, other = _trace(run, f)
        finally:
            run.model = m0
        out[t] = "unread" if _same(base, other) else "built"
    return out


def check_edits(run, params: dict, f=None) -> None:
    """Refuse a run whose params differ from the model's own in a parameter nothing reads. f: as in _programs."""
    p0 = run.model.params0
    edited = {k for k in params if k in p0 and not np.array_equal(
        np.asarray(params[k]), np.broadcast_to(np.asarray(p0[k]), np.shape(params[k])), equal_nan=True)}
    if not edited:
        return
    if getattr(run, "_live", None) is None:
        run._live = live_params(run, f)
    dead = edited - run._live
    if dead:
        raise ValueError(f"{sorted(dead)} edited, but nothing in this config reads them")
