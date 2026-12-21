"""The coupling loop: forcing is read a chunk at a time, one compiled scan steps the chunk, and the
ground is handed what the trees export. Runs batch over seeds or parameters with vmap."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from ..core.model import RAW, Config, Model
from ..core.spatial import tile, untile
from ..ground.contract import SITE_CLASSES, Ground, Ownership, check_ground, classes_of
from ..observe import table as obs
from ..processes import rates
from ..taxa.library import Library

CELL_FIELDS = ("t_cold", "t_warm", "gdd5", "moisture", "soil_maturity", "tas")
CLASS_FIELDS = ("soil_depth", "base_status", "flood_days", "scour")


class Runner:
    def __init__(self, cfg: Config, lib: Library, ground: Ground, chunk: int = 10):
        self.cfg = cfg
        self.lib = lib
        self.ground = ground
        self.chunk = chunk
        self.grid = ground.grid
        self.classes = classes_of(ground)
        self.model = Model(cfg, lib.arrays(rates.BOUND_TRAITS), ground.grid.cell_m, lib.names, self.classes)
        self.params = self.model.params0
        self._static = ground.static()
        gcell = self.grid.global_cells()
        self.gcell = jnp.asarray(tile(gcell, *cfg.tiles) if cfg.tiles else gcell)
        self._scan = jax.jit(self._scan_impl)
        self._scan_batch = {}

    # ---- fields ----------------------------------------------------------------------------------

    def forcing(self, years: range) -> dict:
        f = self.ground.forcing(years)
        keep = set(CELL_FIELDS) | set(CLASS_FIELDS) | {"site_fraction"}
        if self.cfg.water == "tracked":
            keep |= {"pr", "pet"}
        elif self.cfg.drivers == "degree_day_soil_water":
            keep |= {"swc_top", "swc_sub", "pet", "pr"}
        keep |= {"aet_pet_tm", "gdd55", "tas"}
        out = {k: np.asarray(v, float) for k, v in f.items() if k in keep}
        if self.cfg.water == "tracked":
            out["awc"] = np.broadcast_to(self._static["awc"], (len(years),) + self.grid.shape).copy()
        if self.cfg.tiles:
            out = {k: tile(v, *self.cfg.tiles, axis=1) for k, v in out.items()}
        return {k: jnp.asarray(v) for k, v in out.items()}

    def init_state(self, year0: int = 0):
        f = self.ground.forcing(range(year0, year0 + 1))
        frac = f["site_fraction"][0]
        if self.cfg.tiles:
            frac = tile(frac, *self.cfg.tiles)
        lead = frac.shape[:-1]
        return self.model.init_state(lead, frac)

    # ---- edits ----------------------------------------------------------------------------------

    def _cells(self, x, C):
        """A grid-shaped (ny, nx) or (ny, nx, C) array to the state's lead + (C,)."""
        x = np.asarray(x, float)
        x = np.broadcast_to(x[..., None] if x.ndim == 2 else x, self.grid.shape + (C,))
        return jnp.asarray(tile(x, *self.cfg.tiles) if self.cfg.tiles else x)

    def _out(self, x):
        return np.asarray(untile(x, *self.cfg.tiles) if self.cfg.tiles else x)

    def clear(self, state, area, taxa=None, seed=0, year=0):
        """Remove stems over a mask or area fraction per cell (ny, nx), or per cell and class (ny, nx, C),
        of all taxa or the named ones. Returns (state, stems removed (ny, nx, C, T))."""
        tm = np.ones(self.model.T) if taxa is None else np.isin(self.lib.names, list(taxa)).astype(float)
        share = jnp.clip(self._cells(area, self.model.C), 0.0, 1.0)
        st, removed = self.model.clear(state, share, jnp.asarray(tm), self.gcell, seed, year)
        return st, self._out(removed)

    def plant(self, state, taxon: str, stems, height: float = 1.3):
        """Add stems per cell (ny, nx) or per cell and class (ny, nx, C) of one taxon at one height (m).
        Returns (state, stems added (ny, nx, C, T))."""
        st, added = self.model.plant(state, self.lib.names.index(taxon), self._cells(stems, self.model.C), height)
        return st, self._out(added)

    # ---- stepping --------------------------------------------------------------------------------

    def _scan_impl(self, state, f, years, p, seed):
        def body(st, xs):
            fy, y = xs
            return self.model.step(st, fy, y, p, seed, self.gcell)

        return jax.lax.scan(body, state, (f, years))

    def run(self, years: range, seed=0, state=None, params=None, checkpoint: Path | None = None):
        """Returns (final state, raw (year, ..., T, len(RAW)), area (year, ...))."""
        state = self.init_state(years.start) if state is None else state
        p = self.params if params is None else params
        raws, areas = [], []
        for start in range(years.start, years.stop, self.chunk):
            yrs = range(start, min(start + self.chunk, years.stop))
            f = self.forcing(yrs)
            state, (raw, area) = self._scan(state, f, jnp.arange(yrs.start, yrs.stop), p, jnp.uint32(seed))
            raws.append(raw)
            areas.append(area)
            self.ground.accept(yrs[-1], self.export(raw[-1], area[-1]))
            if checkpoint is not None:
                save(state, Path(checkpoint) / f"state_{yrs.stop}.npz")
        raw = jnp.concatenate(raws)
        area = jnp.concatenate(areas)
        if self.cfg.tiles and self.cfg.observe == "stand":
            raw = untile(raw, *self.cfg.tiles, axis=1)
            area = untile(area, *self.cfg.tiles, axis=1)
        return state, np.asarray(raw), np.asarray(area)

    def run_batch(self, years: range, seeds=None, params=None):
        """vmap over seeds (list) and/or params (dict of (B, T) arrays). Returns raw (B, year, ...)."""
        B = len(seeds) if seeds is not None else next(iter(params.values())).shape[0]
        seeds = jnp.asarray(seeds if seeds is not None else [0] * B, jnp.uint32)
        p_axes = None if params is None else 0
        p = self.params if params is None else params
        key = p_axes
        if key not in self._scan_batch:
            self._scan_batch[key] = jax.jit(jax.vmap(self._scan_impl, in_axes=(0, None, None, p_axes, 0)))
        fn = self._scan_batch[key]
        st0 = self.init_state(years.start)
        state = jax.tree.map(lambda x: jnp.broadcast_to(x, (B,) + x.shape), st0)
        raws, areas = [], []
        for start in range(years.start, years.stop, self.chunk):
            yrs = range(start, min(start + self.chunk, years.stop))
            state, (raw, area) = fn(state, self.forcing(yrs), jnp.arange(yrs.start, yrs.stop), p, seeds)
            raws.append(raw)
            areas.append(area)
        raw, area = jnp.concatenate(raws, 1), jnp.concatenate(areas, 1)
        if self.cfg.tiles and self.cfg.observe == "stand":
            raw = untile(raw, *self.cfg.tiles, axis=2)
            area = untile(area, *self.cfg.tiles, axis=2)
        return state, np.asarray(raw), np.asarray(area)

    def export(self, raw, area) -> dict:
        """What the trees hand the ground: crown cover per stand (or aggregate) this year."""
        ca = raw[..., RAW.index("ca")].sum(-1)
        return {"crown_cover": jnp.minimum(1.0, ca / jnp.maximum(area, 1e-9))}

    # ---- output ----------------------------------------------------------------------------------

    def table(self, raw, area, years, member: int = 0):
        return to_table(raw, area, np.asarray(list(years)), self.lib.names, self.cfg.observe, member,
                        [c.name for c in self.classes])


def per_ha(raw, area):
    a = np.maximum(area, 1e-9)[..., None]
    i = {k: n for n, k in enumerate(RAW)}
    stems = raw[..., i["stems"]]
    q = np.stack(
        [
            stems / a * 1e4,
            raw[..., i["ba"]] / a * 1e4,
            np.where(stems > 0, raw[..., i["nh"]] / np.maximum(stems, 1e-12), 0.0),
            raw[..., i["hmax"]],
            np.minimum(1.0, raw[..., i["ca"]] / a),
            raw[..., i["recruits"]] / a * 1e4,
            raw[..., i["deaths"]] / a * 1e4,
        ],
        -1,
    )
    return q


def to_table(raw, area, years, taxa, level, member=0, classes=None):
    q = per_ha(raw, area)
    if level == "stand":
        return obs.from_arrays(q, area, years, taxa, list(classes or SITE_CLASSES), member)
    if level == "row":
        q = q[:, :, None, None]
        area = area[:, :, None, None]
    else:
        q = q[:, None, None, None]
        area = area[:, None, None, None]
    df = obs.from_arrays(q, area, years, taxa, ["all"], member)
    if level == "row":
        df["x"] = -1
    else:
        df["y"] = -1
        df["x"] = -1
    return df


def save(state, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{k: np.asarray(v) for k, v in state.items()})


def load_state(path: Path):
    d = np.load(path)
    return {k: jnp.asarray(d[k]) for k in d.files}


def make(recipe: dict, ground: Ground, lib: Library | None = None, chunk: int = 10, **overrides) -> Runner:
    from ..taxa.library import load as load_taxa
    from .recipe import check, to_config

    cfg = to_config(recipe, **overrides)
    lib = lib or load_taxa(recipe.get("taxa", "british15"))
    errors = check(recipe, lib)["errors"]
    if errors:
        raise ValueError("recipe does not resolve: " + "; ".join(errors))
    check_ground(ground, Ownership(soil=cfg.soil, water=cfg.water), range(0, 1))
    return Runner(cfg, lib, ground, chunk)


__all__ = ["Runner", "make", "to_table", "save", "load_state", "Config", "replace"]
