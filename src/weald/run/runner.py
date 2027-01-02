"""The coupling loop: forcing is read a chunk at a time, one compiled scan steps the chunk, and the
ground is handed what the trees export. Runs batch over seeds or parameters with vmap."""

from __future__ import annotations

import functools
import json
import sys
import warnings
import weakref
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from ..core.model import RAW, Config, Layout, Model
from ..core.spatial import tile, untile
from ..ground.contract import (
    SITE_CLASSES,
    Ground,
    Ownership,
    check_ground,
    classes_of,
    tracked_draw,
)
from ..observe import table as obs
from ..processes import ground_layer, rates
from ..taxa.library import Library

CELL_FIELDS = ("t_cold", "t_warm", "gdd5", "moisture", "soil_maturity", "tas", "fire_intensity")
COLD_MEAN_YEARS = 20  # lpjguess30 vegdynam.cpp establish() and survive(): mtemp_min20
CLOSED_COVER = 0.5  # crown cover over which a starting stand counts as a closed wood for the bins warning
SLOT_FLOOR = 128  # smallest slot count a fitted single-tree run starts from, halving from cfg.slots
SLOT_FIELDS = ("n", "h", "tx", "slow", "d0", "vig", "spot", "tol", "ash_a", "dd_bar", "dd_bar5", "dd_n")
CLASS_FIELDS = ("soil_depth", "base_status", "flood_days", "scour", "wetness", "burned", "gust", "gust_50", "gleyed", "creg_soil", "n_avail", "soil_food", "browse_h")


def _start_slots(cap: int) -> int:
    """Smallest slot count >= SLOT_FLOOR obtained by halving cap (or SLOT_FLOOR if cap cannot halve)."""
    if cap <= SLOT_FLOOR:
        return cap
    m = cap
    while m % 2 == 0 and m // 2 >= SLOT_FLOOR:
        m //= 2
    return m if m < cap else SLOT_FLOOR


def _resize_slots(state: dict, m: int) -> dict:
    """Slice or zero-pad per-slot state arrays to m slots, keeping every tree's slot index."""
    cur = state["n"].shape[-1]
    if cur == m:
        return state
    out = dict(state)
    for k in SLOT_FIELDS:
        if k not in state:
            continue
        v = state[k]
        out[k] = v[..., :m] if m < cur else jnp.pad(v, [(0, 0)] * (v.ndim - 1) + [(0, m - cur)])
    return out


def _u32(x):
    """A seed or year as uint32 (wrapping), so large Python ints work with 64-bit off."""
    return jnp.asarray(np.uint32(int(x) % 2**32))


def _prec(method):
    """Run the method with 64-bit off when the config asks for float32."""

    @functools.wraps(method)
    def wrapped(self, *a, **k):
        cfg = getattr(self, "cfg", None) or (a[0] if a else k.get("cfg"))
        if cfg.dtype == "float32":
            with jax.enable_x64(False):
                return method(self, *a, **k)
        return method(self, *a, **k)

    return wrapped


def bog_is_very_poor(cfg, ground):
    """Refuses wold's ground where wet growth is parted by rates.VERY_POOR_BASE (wet_slope_guess_fed) and bog may lie over it:
    its trees would take the other wet ground's growth, in silence."""
    if cfg.wet_slope_guess_fed is None or cfg.wet_slope_guess_fed == cfg.wet_slope_guess:
        return
    while not hasattr(ground, "under_bog"):  # only wold's MapGround has it
        ground = getattr(ground, "mg", None) or getattr(ground, "inner", None)  # the wrappers in use
        if ground is None:
            return
    say = f"wet_slope_guess {cfg.wet_slope_guess} is for bog, by base status {rates.VERY_POOR_BASE} or less, and {cfg.wet_slope_guess_fed} for the rest"
    if getattr(ground, "grown", None) is not None:
        if not ground.bog_soil:
            raise ValueError(f"{say}; grown bog has the rock's base status under bog_soil=False")
        return
    bog = getattr(ground, "mapped_bog", None)
    if bog is None:
        raise ValueError(f"{say}; this ground does not say that its mapped bog has peat's: use bog_soil=True and wold 3f55288 or later")
    base = np.asarray(ground.slow["base_status"])[ground.at][np.asarray(bog)]
    if (over := int((~(base <= rates.VERY_POOR_BASE)).sum())):
        raise ValueError(f"{say}; {over} of {base.size} mapped bog places are over it, up to {base.max():.3f}")


class Runner:
    @_prec
    def __init__(self, cfg: Config, lib: Library, ground: Ground, chunk: int = 10, hold: bool = False):
        if cfg.drought_form == "line" and cfg.drought_slopes and (pf := getattr(ground, "pet_form", None)) != cfg.drought_slopes:  # no name: refused by the model
            raise ValueError(f"drought line: slopes fitted on {cfg.drought_slopes}'s evaporation, ground's index on {pf}'s; never crossed")
        if getattr(ground, "yearly", False) and chunk != 1:
            raise ValueError(f"{type(ground).__name__} exchanges fields every year: use chunk=1, not {chunk}")
        bog_is_very_poor(cfg, ground)
        if cfg.observe != "stand" and (getattr(ground, "yearly", False) or getattr(ground, "block", None)):  # block: years between its meetings with the trees
            raise ValueError(f'{type(ground).__name__} takes back crown cover by stand: use observe="stand", not {cfg.observe!r}')
        self.cfg = cfg
        if cfg.fit_slots and not self._fit_slots_on:
            warnings.warn("fit_slots is ignored for bins and cohorts", stacklevel=2)
        self.lib = lib
        self.ground = ground
        self.chunk = chunk
        self.hold = hold  # read the ground once per chunk, at its first year, and hold it on the device through the chunk
        self.near = {}  # National's: per-cell fields for every year of the next run, beside the ground's
        self.on_card = False  # run hands back raw and area as device arrays, for a caller that reduces them there
        self.frames = False  # keep each chunk's mean year and its last year only (leading axis 2 a chunk)
        self.padded = False  # National's: pad layouts though the ground is not held, and step whole only the year in which classes move
        self.bucket = 1024  # with hold or padded: stands padded to a multiple of this, so layouts share compiled steps
        self.grid = ground.grid
        self.classes = classes_of(ground)
        self.model = Model(cfg, lib.arrays(rates.BOUND_TRAITS) | lib.optional(rates.OPTIONAL_TRAITS), ground.grid.cell_m, lib.names, self.classes)
        self.params = dict(self.model.params0)  # its own dict: an edit to it is checked against params0
        self._stand_ins = ""
        self.settings = self.settings_line()
        print(self.settings, file=sys.stderr, flush=True)
        self._static = ground.static()
        gcell = self.grid.global_cells()
        self.gcell = jnp.asarray(tile(gcell, *cfg.tiles) if cfg.tiles else gcell)
        self._scan = jax.jit(self._scan_impl)
        self._scan_batch = {}
        self._scan_c = {}
        self._layouts = {}
        self._hist = {}
        self._gm = {}
        self._last_stop = None
        self._last_state = None
        self.slot_cap_hit = False

    # ---- fields ----------------------------------------------------------------------------------

    def forcing(self, years: range) -> dict:
        stop = years.stop  # under hold the chunk's first year stands for all of it
        if self.hold:
            years = range(years.start, years.start + 1)
        # Even the default draw can differ from the ground's supplied rule.
        tracked = self.cfg.water == "tracked" and self.cfg.drought_index == "forclim"
        token = tracked_draw.set(self.cfg.forclim_draw if tracked else None)
        try:
            f = self.ground.forcing(years)
        finally:
            tracked_draw.reset(token)
        f = f | {k: np.broadcast_to(v, (len(years),) + np.shape(v)) for k, v in self.near.items()}
        keep = set(CELL_FIELDS) | set(CLASS_FIELDS) | {"site_fraction"}
        if self.cfg.water == "tracked":
            keep |= {"pr", "pet", "tracked_aet_pet_tm"}
        elif self.cfg.drivers == "degree_day_soil_water":
            keep |= {"swc_top", "swc_sub", "pet", "pr"}
        if self.cfg.wet_rule in ("limits", "graded") or self.cfg.seedling_wet is not None:
            keep.add("water_depth")
        keep |= {"aet_pet_tm", "gdd55", "tas", "est_scale", "browsed", "browse_lost", "seedling_bitten", "seedling_killed", "bramble_cover", "seed_in", "seed_near", "seed_near_rook", "rsds"}
        if self.cfg.browse != "off":
            if "deer" not in f:
                raise ValueError("browse needs deer (per km2 of land) from the ground")
            keep |= {"deer", "grass_round"}
        if self.cfg.exposure_height:
            if "gyc_share" not in f:
                raise ValueError("exposure_height needs gyc_share (Worrell's GYC over its zone's, per cell) from the ground")
            keep.add("gyc_share")
        if self.cfg.esc_climate:
            if "dams" not in f:
                raise ValueError("esc_climate needs dams (DAMS windiness score, per cell) from the ground")
            keep.add("dams")
        if self.cfg.seed_warmth == "pigott":
            if "tx_flower" not in f:
                raise ValueError('seed_warmth="pigott" needs tx_flower (mean daily maximum of July and August) from the ground')
            keep.add("tx_flower")
        if "fire" not in self.cfg.disturbance:
            keep -= {"burned", "fire_intensity"}
        if "storm" not in self.cfg.disturbance:
            keep -= {"gust", "gust_50", "gleyed", "creg_soil"}
        f4 = self.cfg.dtype == "float32"  # cast straight to what the card takes; the running means keep float64 on the host
        out = {k: np.asarray(v, np.float32 if f4 and k not in ("t_cold", "t_warm") else float) for k, v in f.items() if k in keep}
        if self.cfg.soil_food != "off" and "soil_food" in out and np.isnan(out["soil_food"]).any():
            raise ValueError("soil_food is empty somewhere: give every cell and class a value")
        C, nd = self.model.C, 1 + len(self.grid.shape)
        for k in ("gust", "gust_50", "gleyed", "creg_soil", "browse_h"):  # per cell, or per stand with a class axis of 1 or C
            if k in out:
                v = out[k]
                v = v[..., None] if v.ndim == nd else v
                out[k] = np.broadcast_to(v, v.shape[:nd] + (C,)).copy()
        if "burned" in out:
            if "fire_intensity" not in out:
                raise ValueError("burned needs fire_intensity (kW/m) per cell")
            C = self.model.C
            b = out["burned"]
            out["burned"] = np.broadcast_to(b[..., None] if b.ndim == 1 + len(self.grid.shape) else b,
                                            b.shape[: 1 + len(self.grid.shape)] + (C,)).copy()
        if self.cfg.climate == "yearly":
            out["t_cold20"] = self._running_mean("t_cold", years, out["t_cold"], COLD_MEAN_YEARS, stop)
            if self.cfg.seed_warmth == "average":
                out["t_warm20"] = self._running_mean("t_warm", years, out["t_warm"], COLD_MEAN_YEARS, stop)
        if self.cfg.water == "tracked":
            out["awc"] = np.broadcast_to(self._static["awc"], (len(years),) + self.grid.shape).copy()
        if self.cfg.tiles:
            out = {k: tile(v, *self.cfg.tiles, axis=1) for k, v in out.items()}
        self._report_ground(out)
        return {k: jnp.asarray(v) for k, v in out.items()}

    def _running_mean(self, key, years, values, n, stop=None):
        """Mean over the last n years up to each year, from the years this runner has seen in order; a run that
        does not continue the last one starts afresh. Years from the last given up to stop hold its value."""
        hist = self._hist.setdefault(key, {})
        if hist and years.start != max(hist) + 1:
            hist.clear()
        out = []
        for i, y in enumerate(years):
            hist[y] = values[i]
            for old in [k for k in hist if k <= y - n]:
                del hist[old]
            out.append(np.mean([hist[k] for k in sorted(hist)], axis=0))
        for y in range(years.stop, stop or years.stop):
            hist[y] = values[-1]
        return np.stack(out)

    def _geometry(self):
        if self.cfg.representation != "bins":
            return None
        return self.model.d_bins if self.model.dbh_bins else self.model.h_bins

    def load(self, path):
        """A saved state, refused if it was saved under another bin layout or, under yearly climate, without the
        running means of the weather; those are taken up with it."""
        d = np.load(Path(path), allow_pickle=False)
        if HIST in d.files:
            self.take_hist({k: {int(y): d[f"{HIST}|{k}|{y}"] for y in json.loads(str(d[f"{HIST}|{k}"]))} for k in json.loads(str(d[HIST]))})
        elif self.cfg.climate == "yearly":
            raise ValueError(f"{path} was saved without the weather's running means; save with save(state, path, hist=runner.hist())")
        self._last_stop = None
        self._last_state = None
        return load_state(Path(path), self._geometry())

    def save(self, state, path):
        """state and this runner's running means of the weather, so a run taken up in a new process goes on as the unbroken one."""
        save(state, Path(path), self._geometry(), hist=self.hist())

    def hist(self):
        """The running means' years so far: {key: {year: array}}, copies, dtype kept."""
        return {k: {int(y): np.array(v) for y, v in h.items()} for k, h in self._hist.items()}

    def take_hist(self, h):
        self._hist = {k: {int(y): np.array(v) for y, v in hh.items()} for k, hh in h.items()}

    @_prec
    def init_state(self, year0: int = 0, slots: int | None = None):
        if self.cfg.disease_arrival and year0 > self.cfg.disease_arrival[0]:
            raise ValueError("starting after disease_arrival needs the saved infection maps")
        f = self.ground.forcing(range(year0, year0 + 1))
        frac = f["site_fraction"][0]
        if self.cfg.tiles:
            frac = tile(frac, *self.cfg.tiles)
        lead = frac.shape[:-1]
        return self.model.init_state(lead, frac, slots=slots)

    # ---- edits ----------------------------------------------------------------------------------

    def _cells(self, x, C):
        """A grid-shaped (ny, nx) or (ny, nx, C) array to the state's lead + (C,)."""
        x = np.asarray(x, float)
        x = np.broadcast_to(x[..., None] if x.ndim == 2 else x, self.grid.shape + (C,))
        return jnp.asarray(tile(x, *self.cfg.tiles) if self.cfg.tiles else x)

    def _out(self, x):
        return np.asarray(untile(x, *self.cfg.tiles) if self.cfg.tiles else x)

    @_prec
    def clear(self, state, area, taxa=None, seed=0, year=0, heights=None):
        """Remove stems over a mask or area fraction per cell (ny, nx), or per cell and class (ny, nx, C),
        of all taxa or the named ones, and if heights = (lo, hi) only stems in that height range (m).
        Returns (state, stems removed (ny, nx, C, T)); with patch_m2, stems of the patch."""
        tm = np.ones(self.model.T) if taxa is None else np.isin(self.lib.names, list(taxa)).astype(float)
        share = jnp.clip(self._cells(area, self.model.C), 0.0, 1.0)
        st, removed = self.model.clear(state, share, jnp.asarray(tm), self.gcell, _u32(seed), _u32(year),
                                       None if heights is None else tuple(float(x) for x in heights))
        if self._same_state(state):
            self._last_state = self._track_state(st)
        return st, self._out(removed)

    @_prec
    def blow(self, state, gust, seed=0, year=0, gust_50=None, gleyed=None):
        """A storm between years: the year's strongest gust per cell (ny, nx), m/s (and the place's 50-year gust, for
        quine's storm_adapt; and the share of gleyed ground, 0-1, per cell or per cell and class (ny, nx, C)). The rule
        and draws of disturbance="storm". Returns (state, stems felled (ny, nx, C, T)); with patch_m2, stems of the patch."""
        cells = lambda x: jnp.asarray(np.broadcast_to(np.asarray(x, float), self.grid.shape))  # noqa: E731
        g50 = None if gust_50 is None else cells(gust_50)
        wet = None if gleyed is None else self._cells(gleyed, self.model.C)
        st, felled = self.model.blow(state, cells(gust), g50, self.params, self.gcell, _u32(seed), _u32(year), wet)
        if self._same_state(state):
            self._last_state = self._track_state(st)
        return st, self._out(felled)

    @_prec
    def burn(self, state, burned, intensity, seed=0, year=0):
        """A fire lit between years: burned share per cell (ny, nx) or per cell and class (ny, nx, C), intensity
        kW/m per cell (ny, nx). The curve and draws of disturbance="fire". Returns (state, stems killed (ny, nx, C, T)); with patch_m2, stems of the patch."""
        share = jnp.clip(self._cells(burned, self.model.C), 0.0, 1.0)
        kw = jnp.asarray(np.broadcast_to(np.asarray(intensity, float), self.grid.shape))
        st, killed = self.model.burn(state, share, kw, self.params, self.gcell, _u32(seed), _u32(year))
        if self._same_state(state):
            self._last_state = self._track_state(st)
        return st, self._out(killed)

    def dead_wood(self, state):
        """Fresh-volume equivalents (m³ per stand or representative patch). Stocks and cumulative
        decay by cell, stand, taxon and diameter at death. Volume and standing fraction per stand."""
        out = {k: self._out(state[k]) for k in ("standing", "lying", "decayed")}
        up = out["standing"].sum((-2, -1))
        volume = up + out["lying"].sum((-2, -1))
        return out | {"dbh_edges_cm": rates.WOOD_EDGES, "volume": volume,
                      "fraction_standing": up / np.where(volume > 0, volume, 1)}

    def ground_table(self, state):
        """The ground layer's last year by month: {kinds, field: (ny, nx, C, K, 12)} per ha of stand for the fields
        in cfg.ground_fields, and tree floor light (ny, nx, C)."""
        m = self._out(state["gl_month"])
        out = {k: m[..., i] for i, k in enumerate(self.cfg.ground_fields)}
        return out | {"kinds": list(self.model.gl_names), "floor": self._out(state["gl_floor"])}

    @_prec
    def ground_month(self, state, m: int, year: int, seed=0, tas_m=None, much=1.0):
        """Month m (0 = January) of the ground layer of every stand, under last year's tree floor light; arrivals at
        m = 0. Call months 0-11 in order, then step the tree year, with cfg.ground_step = "months". tas_m: the
        month's air temperature per cell (ny, nx), C, else the ground's. much: a factor on the month's growth per cell (ny, nx) or
        one number, on the ungrazed reference too. Returns (state, {kinds, field: (ny, nx, C, K)}
        per ha of stand for every ground_layer.FIELDS)."""
        if self.cfg.ground_layer == "off" or self.cfg.ground_step != "months":
            raise ValueError('ground_month needs ground_layer on and ground_step="months"')
        if getattr(self, "_gm_f", (None,))[0] != year:  # once a year, leaving the running means to the tree year
            hist = {k: dict(v) for k, v in self._hist.items()}
            self._gm_f = (year, {k: v[0] for k, v in self.forcing(range(year, year + 1)).items()})
            self._hist = hist
        f = dict(self._gm_f[1])
        if tas_m is not None:
            t = np.asarray(tas_m, float)
            t = tile(t, *self.cfg.tiles) if self.cfg.tiles else t
            f["tas"] = f["tas"].at[..., m].set(jnp.broadcast_to(jnp.asarray(t), f["tas"].shape[:-1]))
        if m not in self._gm:
            self._gm[m] = jax.jit(lambda st, ff, p, s, y, k: self.model.ground_month(st, ff, m, p, self.gcell, s, y, k))
        k = np.broadcast_to(np.asarray(much, float), self.grid.shape)
        k = jnp.asarray(tile(k, *self.cfg.tiles) if self.cfg.tiles else k)[..., None, None]
        st, row = self._gm[m](state, f, self.params, _u32(seed), _u32(year), k)
        row = self._out(row)
        return st, {"kinds": list(self.model.gl_names)} | {k: row[..., i] for i, k in enumerate(ground_layer.FIELDS)}

    @_prec
    def set_ground(self, state, live, dead):
        """Closing live and dead per cell and kind (ny, nx, K), kg DM/ha of cell, after grazing: the truth. Each
        cell's amounts are shared among its stands by what each held."""
        tl = lambda x: jnp.asarray(tile(np.asarray(x, float), *self.cfg.tiles) if self.cfg.tiles else np.asarray(x, float))  # noqa: E731
        return self.model.set_ground(state, tl(live), tl(dead))

    @_prec
    def below(self, state, height: float):
        """What is within reach: stems, crown cover and leaf area per m2 of stand of the stems shorter
        than height (m), each (ny, nx, C, T)."""
        return {k: self._out(v) for k, v in self.model.below(state, float(height), self.params).items()}

    @_prec
    def plant(self, state, taxon: str, stems, height: float = 1.3, dbh: float | None = None, seed=0, year=0):
        """Add stems per cell (ny, nx) or per cell and class (ny, nx, C) of one taxon at one height (m),
        optionally at a measured dbh (cm, individuals). Returns (state, stems added (ny, nx, C, T)); with patch_m2,
        the stems stand on the patch."""
        st, added = self.model.plant(state, self.lib.names.index(taxon), self._cells(stems, self.model.C), height,
                                     dbh, self.gcell, _u32(seed), _u32(year))
        return st, self._out(added)

    @_prec
    def _check_edits(self, p, f=None):
        """Refuse an edit to a parameter nothing in this config reads, and a config whose own trait changes (against
        the default config's) are all unread; warn on those that are partly unread. f: one year of forcing to trace
        with; without it the ground is asked for year 0."""
        from ..core.reads import check_edits, live_params, trait_reads

        check_edits(self, p, f)
        if getattr(self, "_edits_checked", False):
            return
        self._edits_checked = True
        m = self.model
        base = Model(Config(), m.traits_in, m.cell_m, m.taxa, m.classes).traits
        moved = {k for k in m.traits_in if k in base and not np.array_equal(
            np.asarray(base[k], float), np.asarray(m.traits[k], float), equal_nan=True)}
        if not moved:
            return
        got = trait_reads(self, m.traits_in, only=moved, f=f)
        # a trait the config itself replaces cannot be nudged through its input: ask whether its parameter is live
        p_base = Model(Config(), m.traits_in, m.cell_m, m.taxa, m.classes).params0
        live = live_params(self, f)
        dead = sorted(t for t in moved if got[t] == "unread" and not (t in m.params0 and t in live and not np.array_equal(
            np.asarray(p_base[t]), np.asarray(m.params0[t]), equal_nan=True)))
        if dead and len(dead) == len(moved):
            raise ValueError(f"the config changes {dead}, but nothing in it reads them")
        if dead:
            warnings.warn(f"the config changes {dead} as well, which nothing in it reads", stacklevel=3)

    # ---- stepping --------------------------------------------------------------------------------

    def _scan_with(self, step, state, f, years):
        """Scan step(state, f_year, year) over the chunk, by year or with the held ground; with frames, two rows are
        kept (leading axis 2): the chunk's mean year, then its last year."""
        held = (lambda i: jax.tree.map(lambda v: v[0], f)) if self.hold else (lambda i: jax.tree.map(lambda v: v[i], f))
        if "_full" in state:
            def body(st, fy, y):
                full = st["_full"]
                st, o = step({k: v for k, v in st.items() if k != "_full"}, fy, y)
                return st | {"_full": full | jnp.any(jnp.all(st["n"] > 0, axis=-1))}, o
        else:
            body = step
        if not self.frames:
            if self.hold:
                return jax.lax.scan(lambda st, y: body(st, held(0), y), state, years)
            return jax.lax.scan(lambda st, xs: body(st, xs[0], xs[1]), state, (f, years))
        n = years.shape[0]

        def one(i, c):
            st, acc = c
            st, o = body(st, held(i), years[i])
            return st, jax.tree.map(lambda a, v: a + v, acc, o)

        zero = jax.tree.map(jnp.zeros_like, jax.eval_shape(lambda st: body(st, held(0), years[0])[1], state))
        state, acc = jax.lax.fori_loop(0, n - 1, one, (state, zero))
        state, obs = body(state, held(n - 1), years[n - 1])
        return state, jax.tree.map(lambda a, v: jnp.stack([(a + v) / n, v]), acc, obs)

    def _scan_impl(self, state, f, years, p, seed, gcell):
        return self._scan_with(lambda st, fy, y: self.model.step(st, fy, y, p, seed, gcell), state, f, years)

    # ---- compact stepping -------------------------------------------------------------------------

    CLASSED = {"site_fraction", "swc_top", "swc_sub", "aet_pet_tm", "tracked_aet_pet_tm", "est_scale", "browsed", "browse_lost", "seedling_bitten", "seedling_killed", "bramble_cover", "water_depth"} | set(CLASS_FIELDS)
    STAND = SLOT_FIELDS + ("gl_live", "gl_dead", "gl_age", "gl_ref", "gl_ref_age", "gl_here", "gl_month",
             "gl_floor", "gl_est", "d", "rec_last", "sdl", "ash_young", "wet_streak", "standing", "lying", "decayed")

    def _layout(self, frac, f):
        """A Layout when this chunk's fractions equal the state's, else None (step densely)."""
        if not self.cfg.compact or self.cfg.number != "whole" or "site_fraction" not in f:
            return None
        frac = np.asarray(frac)
        if not np.array_equal(np.asarray(f["site_fraction"]), np.broadcast_to(frac, f["site_fraction"].shape)):
            return None
        key = frac.tobytes()
        if key not in self._layouts:
            lay = Layout(frac, np.asarray(self.model.treeless), np.asarray(self.gcell), bucket=self.bucket if self.hold or self.padded else 0)
            lay.area = jnp.asarray(frac * self.model.cell_area)
            self._layouts = {key: lay}
        return self._layouts[key]

    def _compact_forcing(self, f, lay):
        out = {}
        for k, v in f.items():
            Y = v.shape[0]
            if k in self.CLASSED:
                tail = v.shape[1 + len(lay.lead) + 1 :]
                out[k] = v.reshape((Y, -1) + tail)[:, lay.idx][:, :, None]
            else:
                tail = v.shape[1 + len(lay.lead) :]
                out[k] = v.reshape((Y, -1) + tail)[:, lay.cell]
        return out

    def _compact_state(self, st, lay):
        out = {k: lay.gather(st[k]) for k in self.STAND if k in st}
        out |= {"frac": lay.gather(st["frac"]), "soil": lay.gather(st["soil"])}
        out.update({k: st[k] for k in rates.DISEASES if k in st})
        return out | ({"_full": st["_full"]} if "_full" in st else {})

    def _expand_state(self, dense, st, lay, f, n_years):
        out = dict(dense)
        out.update({k: st[k] for k in rates.DISEASES if k in st})
        if self.cfg.dead_wood:
            # Age wood left on water without stepping trees or observing floor light there.
            water = np.flatnonzero(self.model.treeless)
            if water.size:
                wood = {k: dense[k][..., water, :, :] for k in ("standing", "lying", "decayed")}
                aged = jax.lax.fori_loop(0, n_years, lambda _, w: self.model._age_wood(w), wood)
                for k, v in aged.items():
                    out[k] = dense[k].at[..., water, :, :].set(v)
        for k in list(self.STAND) + ["soil"]:
            if k not in st:
                continue
            d = out[k]
            tail = d.shape[len(lay.lead) + 1 :]
            out[k] = d.reshape((-1,) + tail).at[lay.idx].set(st[k][:, 0]).reshape(d.shape)
        # soil of stands that were not stepped, as step() would have left it
        idle = np.ones(int(np.prod(lay.lead)) * lay.C, bool)
        idle[lay.flat] = False
        idle = jnp.asarray(idle.reshape(lay.lead + (lay.C,)))
        soil = dense["soil"]
        for y in range(n_years):
            if self.cfg.soil == "tracked":
                soil = jnp.where(idle, soil + 0.3 + 0.7 * 0.0, soil)
            else:
                soil = jnp.where(idle, jnp.broadcast_to(f["soil_maturity"][min(y, len(f["soil_maturity"]) - 1)][..., None], soil.shape), soil)
        out["soil"] = jnp.where(idle, soil, out["soil"])
        if "_full" in st:
            out["_full"] = st["_full"]
        return out

    def _scan_compact_impl(self, state, f, years, p, seed, lay):
        return self._scan_with(lambda st, fy, y: self.model.step_compact(st, fy, y, p, seed, lay, self.gcell), state, f, years)

    @staticmethod
    def _still(fraction):
        """Whether the classes keep one share from the chunk's first year to its last."""
        fraction = np.asarray(fraction)
        return np.array_equal(fraction, np.broadcast_to(fraction[:1], fraction.shape))

    def _chunk(self, state, f, yrs, p, seed, batch=False):
        """One chunk, compact when the fractions hold. state is dense; batch: leading member axis."""
        frac0 = state["frac"][0] if batch else state["frac"]
        if self.cfg.representation == "individuals" and self.cfg.patch_m2 is None and "site_fraction" in f:  # a patch speaks for its class's ground, however much
            sf = np.concatenate([np.asarray(frac0)[None], np.asarray(f["site_fraction"])])
            if ((np.diff(sf, axis=0) > 1e-6) & (sf[:-1] > 0) & (np.asarray(self.model.treeless) < 1)).any():  # from nothing, or water and bare, may
                raise ValueError("single trees without patch_m2 do not move with ground that changes class: a class may lose ground, not gain it")
        lay = self._layout(frac0, f)
        if lay is None and (self.hold or self.padded) and self.cfg.compact and len(yrs) > 1 and "site_fraction" in f and self._still(f["site_fraction"]):  # classes move in the first year; the rest is compact
            state, first = self._chunk(state, f if self.hold else {k: v[:1] for k, v in f.items()}, range(yrs.start, yrs.start + 1), p, seed, batch)
            state, rest = self._chunk(state, f if self.hold else {k: v[1:] for k, v in f.items()}, range(yrs.start + 1, yrs.stop), p, seed, batch)
            ax = 1 if batch else 0
            if self.frames:  # one chunk's (mean, last) from the first year's and the rest's, each year weighed once
                k = len(yrs) - 1
                return state, tuple(jnp.stack([(jnp.take(a, 0, ax) + k * jnp.take(b, 0, ax)) / (k + 1), jnp.take(b, 1, ax)], ax) for a, b in zip(first, rest))
            return state, tuple(jnp.concatenate([a, b], axis=ax) for a, b in zip(first, rest))
        years = jnp.arange(yrs.start, yrs.stop)
        if lay is None:
            if batch:
                return self._batch_fn(p)(state, f, years, p, seed, self.gcell)
            return self._scan(state, f, years, p, seed, self.gcell)
        fc = self._compact_forcing(f, lay)
        key = (batch, p is self.params)
        if key not in self._scan_c:
            fn = self._scan_compact_impl
            if batch:
                fn = jax.vmap(fn, in_axes=(0, None, None, None if p is self.params else 0, 0, None))
            self._scan_c[key] = jax.jit(fn)
        if batch:
            sc = jax.vmap(lambda s: self._compact_state(s, lay))(state)
            sc, obs_ = self._scan_c[key](sc, fc, years, p, seed, lay)
            state = jax.vmap(lambda d, s: self._expand_state(d, s, lay, f, len(yrs)))(state, sc)
        else:
            sc = self._compact_state(state, lay)
            sc, obs_ = self._scan_c[key](sc, fc, years, p, seed, lay)
            state = self._expand_state(state, sc, lay, f, len(yrs))
        return state, obs_

    def _batch_fn(self, p):
        key = None if p is self.params else 0
        if key not in self._scan_batch:
            self._scan_batch[key] = jax.jit(jax.vmap(self._scan_impl, in_axes=(0, None, None, key, 0, None)))
        return self._scan_batch[key]

    @staticmethod
    def _track_state(state):
        try:
            return {k: weakref.ref(state[k]) for k in ("n", "h", "frac") if k in state}
        except TypeError:
            return None

    def _same_state(self, state):
        return bool(self._last_state) and all(
            k in state and (v := ref()) is not None and state[k] is v for k, ref in self._last_state.items()
        )

    def _warn_closed(self, state, p):
        """Warn when grouped trees (bins) start from a closed wood: mean classes move as one and overfill, while share classes split and can thin too heavily."""
        if self.cfg.representation != "bins" or not bool(jnp.any(state["n"] > 0)):
            return
        h, n, pe, _ = self.model._elements(state, self.model.live(p))
        area = self.model.stand_area(state["frac"])
        active = (state["frac"] > 0) & (self.model.treeless == 0)
        cover = self.model._per_taxon(state, n * rates.crown_area(h, pe)).sum(-1) / jnp.maximum(area, 1e-9)
        peak = float(jnp.where(active, cover, 0.0).max())
        if peak >= CLOSED_COVER:
            if self.model.mean_bins:
                why = "classes move as one and overfill closed stands"
            else:
                why = "classes split across neighbours and can thin closed stands too heavily"
            warnings.warn(
                f"grouped trees (representation='bins', bin_move='{self.cfg.bin_move}') starting from a closed wood "
                f"(crown cover up to {peak:.2f}): {why}; use representation='individuals' for boxes and closed woods, "
                "and bins only for national runs or bare-ground starts",
                UserWarning,
                stacklevel=4,
            )

    @property
    def _single_trees(self) -> bool:
        return self.cfg.representation == "individuals" and not self.cfg.cohort_sizes

    @property
    def _fit_slots_on(self) -> bool:
        return self.cfg.fit_slots and self._single_trees

    @staticmethod
    def _fit_start(state, cap: int) -> int:
        occ = jnp.any(state["n"] > 0, axis=tuple(range(state["n"].ndim - 1)))
        used = np.flatnonzero(np.asarray(occ))
        need = int(used[-1]) + 1 if used.size else 0
        m = _start_slots(cap)
        while m <= need and m < cap:
            m = min(2 * m, cap)
        return m

    def _run_chunk(self, state, f, yrs, p, seed, batch=False):
        """Only commit a chunk once it fits. Reuse its forcing and the original year's keys."""
        if not self._single_trees:
            return self._chunk(state, f, yrs, p, seed, batch)
        cap = self.cfg.slots
        flags = jnp.zeros(seed.shape if batch else (), bool)
        if not self._fit_slots_on:
            state, obs = self._chunk(state | {"_full": flags}, f, yrs, p, seed, batch)
            self._full_hit = self._full_hit | state.pop("_full")
            return state, obs
        while True:
            width = state["n"].shape[-1]
            self._slots_run.append(width)
            trial, obs = self._chunk(state | {"_full": flags}, f, yrs, p, seed, batch)
            full = trial.pop("_full")
            if width >= cap:
                self._full_hit = self._full_hit | full
                return trial, obs
            if not bool(jnp.any(full)):
                return trial, obs
            state = _resize_slots(state, min(2 * width, cap))

    def _finish_slot_cap(self, state):
        self.slot_cap_hit = bool(self._single_trees and jnp.any(self._full_hit))
        if self.slot_cap_hit:
            warnings.warn(
                f"single-tree stand reached all {state['n'].shape[-1]} slots. Use a wider state to avoid losing recruits.",
                UserWarning,
                stacklevel=4,
            )

    @_prec
    def run(self, years: range, seed=0, state=None, params=None, checkpoint: Path | None = None, fields=None, *, continuing: bool = False):
        """Returns (final state, raw (year, ..., T, len(RAW)), area (year, ...)). fields: what `forcing(years)` gave, cut before; only for years that are one chunk.
        continuing: set True when resuming an already-started bins run whose state was copied or reloaded (e.g. National)."""
        if fields is not None and len(years) > self.chunk:
            raise ValueError(f"fields cut before are for one chunk of {self.chunk} years, not {len(years)}")
        p = self.params if params is None else params
        self.model.check_params(p)
        if state is not None and not continuing and not (years.start == self._last_stop and self._same_state(state)):
            self._warn_closed(state, p)
        fit = self._fit_slots_on
        cap = self.cfg.slots
        if state is None:
            state = self.init_state(years.start, slots=_start_slots(cap) if fit else None)
        elif fit:
            if state["n"].shape[-1] > cap:
                raise ValueError("starting state exceeds configured slots")
            state = _resize_slots(state, self._fit_start(state, cap))
        if self.cfg.disease_arrival:
            missing = set(rates.DISEASES).intersection(self.cfg.mortality).difference(state)
            if missing:
                if years.start > self.cfg.disease_arrival[0]:
                    raise ValueError("resuming after disease_arrival needs the saved infection maps")
                state = self.model.absent_diseases(self.grid.shape) | state
        self._slots_run = []
        self._full_hit = jnp.zeros((), bool)
        self.slot_cap_hit = False
        raws, areas = [], []
        for start in range(years.start, years.stop, self.chunk):
            yrs = range(start, min(start + self.chunk, years.stop))
            f = self.forcing(yrs) if fields is None else fields
            if fields is not None:
                self._report_ground(f)
            if start == years.start:  # on the run's own first year: asking for another would rewind the ground and the running means
                self._check_edits(p, {k: v[:1] for k, v in f.items()})
            state, (raw, area) = self._run_chunk(state, f, yrs, p, _u32(seed))
            raws.append(raw)
            areas.append(area)
            self.ground.accept(yrs[-1], self.export(raw[-1], area[-1]) if self.cfg.observe == "stand" else {})
            if checkpoint is not None:
                self.save(_resize_slots(state, cap) if fit else state, Path(checkpoint) / f"state_{yrs.stop}.npz")
        if fit:
            state = _resize_slots(state, cap)
        self._finish_slot_cap(state)
        self._last_stop = years.stop
        self._last_state = self._track_state(state)
        raw = jnp.concatenate(raws)
        area = jnp.concatenate(areas)
        if self.cfg.tiles and self.cfg.observe == "stand":
            raw = untile(raw, *self.cfg.tiles, axis=1)
            area = untile(area, *self.cfg.tiles, axis=1)
        return (state, raw, area) if self.on_card else (state, np.asarray(raw), np.asarray(area))

    @_prec
    def run_batch(self, years: range, seeds=None, params=None):
        """vmap over seeds (list) and/or params (dict of (B, T) arrays). Returns raw (B, year, ...)."""
        B = len(seeds) if seeds is not None else next(iter(params.values())).shape[0]
        seeds = jnp.asarray(np.asarray([int(x) % 2**32 for x in (seeds if seeds is not None else [0] * B)], np.uint32))
        p = self.params if params is None else params
        self.model.check_params(p)
        fit = self._fit_slots_on
        cap = self.cfg.slots
        st0 = self.init_state(years.start, slots=_start_slots(cap) if fit else None)
        state = jax.tree.map(lambda x: jnp.broadcast_to(x, (B,) + x.shape), st0)
        self._slots_run = []
        self._full_hit = jnp.zeros((B,), bool)
        self.slot_cap_hit = False
        raws, areas = [], []
        for start in range(years.start, years.stop, self.chunk):
            yrs = range(start, min(start + self.chunk, years.stop))
            f = self.forcing(yrs)
            state, (raw, area) = self._run_chunk(state, f, yrs, p, seeds, batch=True)
            raws.append(raw)
            areas.append(area)
        if fit:
            state = _resize_slots(state, cap)
        self._finish_slot_cap(state)
        raw, area = jnp.concatenate(raws, 1), jnp.concatenate(areas, 1)
        if self.cfg.tiles and self.cfg.observe == "stand":
            raw = untile(raw, *self.cfg.tiles, axis=2)
            area = untile(area, *self.cfg.tiles, axis=2)
        return state, np.asarray(raw), np.asarray(area)

    def _report_ground(self, f):
        """Only the chunk tells us which optional fields the ground supplied."""
        c = self.cfg
        missing = []
        if c.wet_rule in ("limits", "graded") and c.wet_slope is None and "water_depth" not in f:
            missing.append("water_depth=99m")
        if "storm" in c.disturbance and (c.gales or c.storm_rule == "lift"):
            if "gleyed" not in f:
                missing.append("gleyed=0")
            if "creg_soil" not in f:
                missing.append("creg_soil=1")
        stand_ins = " stand-ins: " + " ".join(missing) if missing else ""
        if stand_ins != self._stand_ins:
            self._stand_ins = stand_ins
            self.settings = self.settings_line()
            print(self.settings, file=sys.stderr, flush=True)

    def settings_line(self) -> str:
        """One line of what decides entry, light, death, crowns and drought, with each kind's young and where it came from."""
        c, names = self.cfg, list(self.lib.names)
        young = ""
        if c.establishment == "counted_young":
            young = " young " + ",".join(f"{t}={v:.3g}({'young_oak:' + c.young_oak if t == 'oak' and c.young_oak else 'young_m2' if t in dict(c.young_m2) else 'young_end:' + str(c.young_end)})"
                                         for t, v in zip(names, self.model._young_m2))
        hz = f" hazel l0={c.young_hazel_l0} seed={c.young_hazel_seed} leaf_crown={dict(c.leaf_crown).get('hazel')}" if "hazel" in names else ""
        dr = f" drought={c.drought_form}" + (f"/{c.drought_end}/{c.drought_slopes}" if c.drought_form == "line" else "")
        return (f"weald settings: rep={c.representation} establishment={c.establishment} room={c.entry_room} entry_fit={c.entry_fit}"
                f" young_light={c.young_light} est_light={c.est_light} mortality={','.join(c.mortality)} crowns={c.crowns}"
                f"{'/elm:' + c.crown_elm + '/ash:' + c.crown_ash if c.crowns != 'today' else ''}{hz}{dr} growth_mean={c.growth_mean}"
                f" disturbance={c.disturbance}{' disease=' + c.disease if c.disease else ''}{' arrival=' + str(c.disease_arrival) if c.disease_arrival else ''}{' ash_inherit=' + str(c.ash_inherit) if c.ash_inherit else ''}{young}" + (f" entry_cap={c.entry_cap} count_once={c.count_once}" if c.establishment == "counted_young" else "")
                + (f" light_spots={c.light_spots}/{c.light_spots_keep:.3g}" if c.light_spots else "")
                + (" dead_wood=True" if c.dead_wood else "") + self._stand_ins)

    def export(self, raw, area) -> dict:
        """What the trees hand the ground: crown cover per stand (ny, nx, C), from one year's raw and area as the step
        gives them (observe="stand"; cut into tiles where the config has them)."""
        ca = raw[..., RAW.index("ca")].sum(-1)
        cover = jnp.minimum(1.0, ca / jnp.maximum(area, 1e-9))
        return {"crown_cover": untile(cover, *self.cfg.tiles) if self.cfg.tiles else cover}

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


GEOMETRY = "_bin_centres"


HIST = "_weather_means"


def save(state, path: Path, h_bins=None, hist=None):
    """Save a state; bins states carry their bin centres so a resume under another layout is refused; hist, a runner's
    running means of the weather (Runner.hist), so yearly climate goes on as unbroken."""
    path.parent.mkdir(parents=True, exist_ok=True)
    extra = {} if h_bins is None else {GEOMETRY: np.asarray(h_bins)}
    if hist is not None:
        extra[HIST] = np.asarray(json.dumps(sorted(hist)))
        for k, h in hist.items():
            extra[f"{HIST}|{k}"] = np.asarray(json.dumps(sorted(h)))
            extra |= {f"{HIST}|{k}|{y}": np.asarray(v) for y, v in h.items()}
    np.savez(path, **{k: np.asarray(v) for k, v in state.items()}, **extra)


def load_state(path: Path, h_bins=None):
    """Load a state; with h_bins (a bins runner's model.h_bins), raise unless it was saved with the same centres."""
    d = np.load(path)
    if h_bins is not None:
        saved = d[GEOMETRY] if GEOMETRY in d.files else None
        if saved is None or saved.shape != np.shape(h_bins) or not np.allclose(saved, np.asarray(h_bins), rtol=0, atol=1e-12):
            raise ValueError(f"{path} was saved under another bin layout (or none recorded); rerun it from the start")
    return {k: jnp.asarray(d[k]) for k in d.files if k != GEOMETRY and not k.startswith(HIST)}


def make(recipe: dict, ground: Ground, lib: Library | None = None, chunk: int = 10, hold: bool = False, year0: int = 0, **overrides) -> Runner:
    """year0: the first year to be run, the one the ground is checked on; a ground taken up later cannot be asked for year 0."""
    from ..taxa.library import load as load_taxa
    from .recipe import check, to_config

    cfg = to_config(recipe, **overrides)
    lib = lib or load_taxa(recipe.get("taxa", "british15"))
    errors = check(recipe, lib)["errors"]
    if errors:
        raise ValueError("recipe does not resolve: " + "; ".join(errors))
    index = cfg.drought_index if cfg.drivers == "degree_day_soil_water" and cfg.est_gate == "index" else None
    check_ground(ground, Ownership(soil=cfg.soil, water=cfg.water, index=index), range(year0, year0 + 1))
    return Runner(cfg, lib, ground, chunk, hold)


__all__ = ["Runner", "make", "to_table", "save", "load_state", "Config", "replace"]
