"""A national run in blocks: each block of the grid runs a period on the device in turn, its state kept on the host
between periods. Seed crosses block edges, and travels beyond the local kernel's support (the far tail), once a period
on the whole map. Far seed lands as whole founders by keyed chance."""

from __future__ import annotations

import functools
import os
import pickle
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from weald.core import rng as hashes
from weald.core.model import CAUSES, GAP_LIGHT, P_TOLERANT, P_VIGOUR, RAW, _normal
from weald.processes import browse, rates

BY_SPECIES = ("browsed", "flood")  # causes kept per taxon in the frames: where the kind of tree is the question

# Bullock et al. 2017 (J. Ecol. 105:6-19) log-sech group kernels (a m, b), by dispersal mode; the group fit, not the
# species'. Jay- and thrush-carried trees take the vertebrate (not rodent) group: a choice.
FAR_GROUPS = {"logsech": {"wind": (19.709, 0.5853), "vertebrate": (49.997, 1.3989)},
              "exppow": {"wind": (0.5602, 0.4289), "vertebrate": (1e-8, 0.1246)}}  # Bullock's two fits; the tails differ by orders
FAR_MODE = {"oak": "vertebrate", "hazel": "vertebrate", "beech": "vertebrate", "yew": "vertebrate", "holly": "vertebrate",
            "rowan": "vertebrate", "juniper": "vertebrate"}  # the rest: wind
TRAVEL = {"oak": "jay", "hazel": "jay", "beech": "jay", "yew": "thrush", "holly": "thrush", "rowan": "thrush",
          "juniper": "thrush"}  # the rest: wind; one far_q each (tree-round/12-far-tail-rule.md)
# Seeds past 12 km of 100,000 that fall, low / middle / high (librarian far-seed-shares-1.md, corrected 25 Dec 2026); pine from a model with
# measured wind, birch and ash worked from it, the rest guesses. Willow, aspen, juniper, yew and holly: none found, no far seed.
FAR_SHARE_12KM = {"pine": (0.7, 5.0, 30.0), "birch": (1.0, 15.0, 150.0), "elm": (0.01, 0.5, 3.0), "alder": (0.01, 0.3, 3.0),
                  "lime": (0.005, 0.05, 0.5), "ash": (0.003, 0.02, 0.3), "oak": (0.0, 0.01, 1.0), "hazel": (0.0, 0.01, 1.0), "beech": (0.0, 0.01, 1.0)}
FAR_GROUP_12KM = {"wind": 1.13, "vertebrate": 1160.0}  # the log-sech group kernel's own seeds past 12 km of 100,000
# seeds fallen for one young tree, the same at every level so that a level moves the share alone; elm, lime and ash unfound (ash's 55 withdrawn), 1,100 assumed
FAR_SEEDS_YOUNG = {"pine": 600.0, "birch": 900.0, "alder": 900.0, "oak": 200.0, "hazel": 1000.0, "beech": 300.0, "elm": 1100.0, "lime": 1100.0, "ash": 1100.0}
FAR_LEVELS = ("low", "middle", "high")


def far_q_set(level: str) -> dict:
    """far_q by taxon at `level` (all slow | all middle | all fast: low | middle | high): young trees per far seed landed, share past 12 km over the group
    kernel's, over seeds a young tree."""
    i = FAR_LEVELS.index(level)
    return {k: v[i] / FAR_GROUP_12KM[FAR_MODE.get(k, "wind")] / FAR_SEEDS_YOUNG[k] for k, v in FAR_SHARE_12KM.items()}


OPEN_FLOOR = GAP_LIGHT  # floor light over which a stand counts as open, for the young-entering report
FOUNDER_SEED = 1.0  # founder "seed": seeds/m2/yr on a cell for the period after a founder lands there; as seed_rain, a prior
FOUNDER_H = 1.3  # founder "tree": one stem of this height (m) in the square's first stand that can hold trees, the young tree seeds_per_tree counts


def logsech(r, a, b):
    """Bullock 2017 log-sech dispersal density per m2 at distance r (m); integrates to 1 over the plane."""
    x = np.maximum(r, 1e-9) / a
    return 1.0 / (np.pi**2 * b * np.maximum(r, 1e-9) ** 2 * (x ** (1 / b) + x ** (-1 / b)))


def exppow(r, a, b):
    """Bullock 2017 exponential-power density per m2: b / (2 pi a^2 Gamma(2/b)) exp(-(r/a)^b)."""
    from math import lgamma

    return np.exp(np.log(b / (2 * np.pi * a**2)) - lgamma(2 / b) - (np.maximum(r, 0) / a) ** b)


def far_kernel(family, a, b, cell_m, support_m, radius_km, reach=(None, None)):
    """Expected seeds per source seed landing in each cell, beyond support_m only (the local kernel covers the rest).
    reach: the most cells (y, x) a seed can go and still land on the map; what lies past it is not worked."""
    R = int(radius_km * 1000 / cell_m)
    Ry, Rx = (R if m is None else min(R, m) for m in reach)
    yy, xx = np.mgrid[-Ry : Ry + 1, -Rx : Rx + 1] * cell_m
    r = np.hypot(yy, xx)
    f = logsech(r, a, b) if family == "logsech" else exppow(r, a, b)
    return np.where(r > support_m, f * cell_m**2, 0.0)


GRASS_ROUND_KM = 5.0  # wights' browse.taken: open grass over the 5 x 5 km block centred on the square, weighted by land


def grass_round(grass, land, cell_m, km=GRASS_ROUND_KM):
    """Mean of grass over the km x km block centred on each cell, each cell weighted by its land share, cut at the edge."""
    R = int(km * 1000 // cell_m) // 2
    K = np.ones((2 * R + 1, 2 * R + 1))
    return np.maximum(fftconv(grass * land, K), 0) / np.maximum(fftconv(land, K), 1e-9)


def fftconv(P, K, wrap_x=False):
    """'same' 2D convolution of P (ny, nx) with a kernel K of odd sides, zero outside; wrap_x: round in x, every copy of
    the map's columns summed onto it."""
    ny, nx = P.shape
    R, Rx = K.shape[0] // 2, K.shape[1] // 2
    if wrap_x:
        Kw = np.zeros((K.shape[0], nx))
        np.add.at(Kw, (slice(None), (np.arange(K.shape[1]) - Rx) % nx), K)
        sy = ny + 2 * R
        out = np.fft.irfft2(np.fft.rfft2(P, (sy, nx)) * np.fft.rfft2(Kw, (sy, nx)), (sy, nx))
        return out[R : R + ny]
    sy, sx = ny + 2 * R, nx + 2 * Rx
    out = np.fft.irfft2(np.fft.rfft2(P, (sy, sx)) * np.fft.rfft2(K, (sy, sx)), (sy, sx))
    return out[R : R + ny, Rx : Rx + nx]


def keyed_uniform(seed, period, shape):
    """Uniforms keyed by (seed, period) and position on the national grid, so a cell's draw is the same whichever
    block it sits in."""
    return np.random.default_rng([seed, 104729, period]).random(shape)


@dataclass
class Block:
    y0: int
    x0: int
    ny: int
    nx: int
    runner: object = None
    state: object = None
    continued: bool = False

PAD = 16384  # compact copies pad their stand count to a multiple of this, so few gather shapes are compiled


def _big(v, lead):
    """Per stand and taxon; small fields go whole."""
    return v.ndim > len(lead) and v.shape[: len(lead)] == lead


@jax.jit
def _squeeze(big, pad, empty):
    """The rows pad of each big field, and whether any of its empty stands holds a thing; compiled as one."""
    flat = {k: v.reshape((-1,) + v.shape[empty.ndim :]) for k, v in big.items()}
    held = {k: ((v != 0).any(tuple(range(1, v.ndim))) & empty.reshape(-1)).any() for k, v in flat.items()}
    return {k: v[pad] for k, v in flat.items()}, held


@jax.jit
def _holding(big, empty):
    """Per stand, whether any big field holds a thing there, leaving out fields that hold one in most empty stands
    (a value every stand carries, as soil's age; those are copied whole); compiled as one."""
    any_ = jnp.zeros(empty.shape, bool)
    for v in big.values():
        h = (v != 0).any(tuple(range(empty.ndim, v.ndim)))
        any_ = any_ | (h & (2 * (h & empty).sum() <= empty.sum()))
    return any_


@functools.partial(jax.jit, static_argnums=2)
def _spread(rows, pad, lead):
    """The dense fields back from their squeezed rows; compiled as one."""
    return {k: jnp.zeros((int(np.prod(lead)),) + v.shape[1:], v.dtype).at[pad].set(v).reshape(lead + v.shape[1:]) for k, v in rows.items()}


def compact_get(st, stay=False):
    """A block state copied to the host (left on the device with stay) with only its occupied stands (frac > 0) of each per-stand, per-taxon field that
    is zero in every empty stand; other fields are copied whole."""
    frac = np.asarray(jax.device_get(st["frac"]))
    lead = frac.shape
    big = {k: v for k, v in st.items() if _big(v, lead)}
    # the occupied stands and any other that holds a thing (stepped as padding while empty), so every per-stand field goes compact
    keep = (frac > 0) | np.asarray(jax.device_get(_holding(big, jnp.asarray(frac == 0))))
    idx = np.flatnonzero(keep.reshape(-1))
    rows, held = _squeeze(big, _padded(idx), jnp.asarray(~keep))
    held = jax.device_get(held)
    led = {k for k, h in held.items() if not h}
    out = {k: rows[k] if k in led else v for k, v in st.items()}
    if stay:  # the padding up to PAD off, on the device too
        out = {k: v[: len(idx)] if k in led else v for k, v in out.items()}
    else:
        out = {k: np.asarray(v)[: len(idx) if k in led else None] for k, v in jax.device_get(out).items()}
    out, dtypes = _narrow(out)
    return {"lead": lead, "idx": idx, "fields": out, "led": led, "dtypes": dtypes}


def _narrow(fields):
    """Single trees' taxon as uint8 and slow-year count as uint16 while a state waits (both whole numbers, so exact);
    the dtypes they go back to."""
    if "tx" not in fields or np.ndim(fields["slow"]) != np.ndim(fields["tx"]):
        return fields, {}
    small = {"tx": np.uint8, "slow": np.uint16}
    dtypes = {k: fields[k].dtype for k in small}
    return fields | {k: fields[k].astype(t) for k, t in small.items()}, dtypes


def _widen(c):
    return {k: v.astype(c["dtypes"][k]) if k in c.get("dtypes", {}) else v for k, v in c["fields"].items()}


def _padded(idx):
    """The occupied stands' numbers, filled up to a multiple of PAD with the first of them."""
    n = max(-(-len(idx) // PAD) * PAD, PAD)
    return np.concatenate([idx, np.full(n - len(idx), idx[0] if len(idx) else 0)]).astype(np.int32)


def pack(st):
    """A host block state with only its occupied stands kept in each per-taxon field that is zero in every empty stand
    (the form compact_get makes); a packed state is returned as it is."""
    if st is None or "idx" in st:
        return st
    frac = np.asarray(st["frac"])
    lead, empty = frac.shape, frac.reshape(-1) == 0
    idx = np.flatnonzero(~empty)
    out, led = {}, set()
    for k, v in st.items():
        v = np.asarray(v)
        flat = v.reshape((empty.size,) + v.shape[len(lead):]) if v.ndim > len(lead) and v.shape[: len(lead)] == lead else None
        if flat is not None and not flat[empty].any():
            out[k], _ = flat[idx], led.add(k)
        else:
            out[k] = v
    return {"lead": lead, "idx": idx, "fields": out, "led": led}


def unpack(c):
    """The dense host state from pack's form."""
    if c is None or "idx" not in c:
        return c
    st = {}
    for k, v in _widen(c).items():
        if k in c["led"]:
            dense = np.zeros((int(np.prod(c["lead"])),) + v.shape[1:], v.dtype)
            dense[c["idx"]] = v
            st[k] = dense.reshape(tuple(c["lead"]) + v.shape[1:])
        else:
            st[k] = v
    return st


def compact_put(c):
    """The dense state back on the device from compact_get's copy."""
    lead, idx, led = c["lead"], c["idx"], c["led"]
    pad = _padded(idx)

    def full(v):
        if isinstance(v, jax.Array):
            return jnp.concatenate([v, jnp.repeat(v[:1], len(pad) - len(idx), 0)]) if len(idx) else jnp.zeros((len(pad),) + v.shape[1:], v.dtype)
        return np.concatenate([v, np.repeat(v[:1], len(pad) - len(idx), 0)]) if len(idx) else np.zeros((len(pad),) + v.shape[1:], v.dtype)

    fields = _widen(c)
    dense = _spread({k: full(v) for k, v in fields.items() if k in led}, pad, tuple(lead))
    return {k: dense[k] if k in led else jnp.asarray(v) for k, v in fields.items()}


def blocks(NY, NX, by, bx, land):
    """Windows of by x bx cells that hold any land."""
    out = []
    for y0 in range(0, NY, by):
        for x0 in range(0, NX, bx):
            ny, nx = min(by, NY - y0), min(bx, NX - x0)
            if land[y0 : y0 + ny, x0 : x0 + nx].any():
                out.append(Block(y0, x0, ny, nx))
    return out


@functools.partial(jax.jit, static_argnums=(2, 3), static_argnames=("framed",))
def _kept(raw, area, browsing, lit=False, dry=None, bar=None, framed=False):
    """A period's yearly outputs (year, ny, nx, C, T, RAW), summed over the classes on the card to what a frame holds.
    framed: raw holds, for each chunk, its mean year then its last (Runner.frames); flows are the chunks' means, stocks
    the last year; young entering by floor light (lit) is then the chunks' last years, not every year."""
    k, a = RAW.index, raw[-1]
    flows, yearly, y_area = (raw[0::2], raw[1::2], area[1::2]) if framed else (raw, raw, area)  # chunks' mean years, equal chunks
    on = area[-1].sum(-1)
    on = jnp.where(on > 0, on, 1.0)
    out = {f: a[..., k(f)].sum(-2) for f in ("ba", "ca", "stems", "lit")}
    out |= {f: National._seeds_out(None, None, a, f) for f in ("seeds", "could")}
    out |= {"seeds_mean": flows[..., k("seeds")].mean(0).sum(-2)}  # the period's mean year, cool summers with the warm
    out |= {f: a[..., k(f)].sum((-1, -2)) / on for f in ("floor", "gap")}
    out |= {"hmax": a[..., k("hmax")].max((-1, -2)), "dead": flows[..., jnp.asarray([k(c) for c in CAUSES])].mean(0).sum(-3)}  # dead (ny, nx, T, cause)
    out |= {"capped": flows[..., k("capped")].mean(0).sum(-2)}  # m2 of stand a year where counted entry sits at its cap (ny, nx, T)
    if lit:  # young entering (seed and sprouts) by stand where the year-end floor light is over OPEN_FLOOR and where not; ground that can hold trees
        land = y_area * (1.0 if dry is None else dry)
        a_c = jnp.where(land > 0, land, 1.0)
        open_ = (yearly[..., 0, k("floor")] / a_c > OPEN_FLOOR) & (land > 0)
        under = ~open_ & (land > 0)
        rec = yearly[..., k("recruits")]
        out |= {"rec_open": (rec * open_[..., None]).sum(-2).mean(0), "rec_under": (rec * under[..., None]).sum(-2).mean(0),
                "area_open": (land * open_).sum(-1).mean(0), "area_under": (land * under).sum(-1).mean(0)}
        if bar is not None:  # the door: ground a year whose floor light lets each kind enter (its entry bar, (T,))
            out["area_door"] = (land[..., None] * ((yearly[..., 0, k("floor")] / a_c)[..., None] >= bar)).sum(-2).mean(0)
    if browsing:
        out |= {f: flows[..., 0, 0, k(f)].mean(0) for f in ("eaten", "offered")}
        out |= {"grass": a[..., 0, 0, k("grass")], "bitten": flows[..., 0, :, k("bitten")].mean(0)}
    return out


def _landing(m, st, stems, some):
    """Founders of every kind, stems (..., C, T), set down in one compiled step, kind after kind; a kind with none leaves the state alone."""
    dt = {k: v.dtype for k, v in st.items()}
    for t in range(stems.shape[-1]):
        st = jax.lax.cond(some[t], lambda s, t=t: {k: v.astype(dt[k]) for k, v in m.plant(s, t, stems[..., t], FOUNDER_H)[0].items()}, lambda s: s, st)
    return st


@jax.jit
def _crowded(n, frac, treeless):
    """Stands of single trees with every place taken, and all stands that can bear trees."""
    on = (frac > 0) & (treeless == 0)
    return jnp.stack([(on & (n > 0).all(-1)).sum(), on.sum()])


TREE_FIELDS = ("n", "h", "tx", "slow", "d0", "vig", "tol", "dd_bar", "dd_bar5", "dd_n")  # what a single tree carries, all set by _sow
SOW_STANDS = 2048  # stands planted in one compiled step


def _sow(st, w, cls, g, there, new, rest, height, seed, year, d0=0.0):
    """Founders of every kind (S, T) among single trees on the stands at w, (y, x, class) each (S,), kind after kind: a stand that
    holds the kind takes `there` whole trees, another `new` and one slot counting `rest` of a tree. Model.plant's answer; w past
    the block's edge is padding. d0: the planted stems' width over the allometric one (Model.plant's at their height)."""
    ch0 = hashes.cell_hash(g, seed, year, P_VIGOUR)
    ch_tol = hashes.cell_hash(g, seed, year, P_TOLERANT)

    def kind(s, x):
        t, there, new, rest = x
        here = jnp.where(s["tx"] == t, jnp.maximum(s["n"], 0), 0).sum(-1) >= 1  # a whole tree of the kind, not a sliver

        def put(s, k, count):
            free = s["n"] <= 0
            on = free & (jnp.cumsum(free, -1) <= k[:, None])
            out = s | {"n": jnp.where(on, count[:, None], s["n"]), "h": jnp.where(on, height, s["h"]), "tx": jnp.where(on, t, s["tx"]), "slow": jnp.where(on, 0, s["slow"])}
            for f in ("d0", "dd_bar", "dd_bar5", "dd_n"):
                if f in s:
                    out[f] = jnp.where(on, d0 if f == "d0" else 0, s[f])
            if "vig" in s:
                u = hashes.uniform(hashes.element_hash_cls(hashes.cell_hash(ch0, t, 0, P_VIGOUR), cls[:, None], s["n"].shape[-1:]))[:, 0]
                out["vig"] = jnp.where(on, _normal(u), s["vig"])
            if "tol" in s:
                u = hashes.uniform(hashes.element_hash_cls(hashes.cell_hash(ch_tol, t, 0, P_TOLERANT), cls[:, None], s["n"].shape[-1:]))[:, 0]
                out["tol"] = jnp.where(on, u, s["tol"])
            return {k: v.astype(s[k].dtype) for k, v in out.items()}

        s = put(s, jnp.where(here, there, new), jnp.ones_like(rest))
        return put(s, jnp.where(here, 0, rest > 0), rest), None

    slots = [k for k in TREE_FIELDS if k in st]
    part, _ = jax.lax.scan(kind, {k: st[k].at[w].get(mode="clip") for k in slots}, (jnp.arange(there.shape[-1]), there.T, new.T, rest.T))
    return st | {k: st[k].at[w].set(part[k], mode="drop") for k in slots}


class National:
    """make(block) returns a Runner on that block's ground (with seed_add and seed_near); the grounds' taxa follow the library."""

    def __init__(self, make, NY, NX, by, bx, land, cell_m=1000.0, far=False, far_km=300.0, seed=0, far_q=None, state_copy="sync", wrap_x=False, founder="tree", far_crop="counted", ahead=False):
        if far and far_q is None:
            raise ValueError("far seed needs far_q: recruits per far seed for each way of travel")
        self.bl = blocks(NY, NX, by, bx, land)
        self.NY, self.NX, self.cell_m, self.seed = NY, NX, cell_m, seed
        self.wrap_x = wrap_x  # neighbour seed leaving the west or east side comes in at the other
        self.land = np.asarray(land, float)
        self.grass = None  # open grass share per cell at the last period's end, for grass_round
        # block states between periods: sync (copied to the host), compact (only occupied stands copied), kept (the same, left on the accelerator), device (kept whole on the
        # accelerator), or overlap (copied
        # to the host in a thread while the next block steps, at most one copy pending)
        self.state_copy = state_copy
        self.stands_full = None  # single trees: share of stands with no free place at the last period's end
        self._pool = ThreadPoolExecutor(1) if state_copy == "overlap" else None
        # ahead: a thread cuts the next block's fields while this one steps, one block ahead and never past the period, whose
        # water waits for the crowns of the last. Same answer to the bit; its seconds go to `beside`, not into `timing`'s sum.
        self._ahead = ThreadPoolExecutor(1) if ahead else None
        self.water = None  # the one ground all blocks share, if it keeps its own memory (save(path, year), load(path) -> year)
        self._water_files = []
        self.beside = {}
        for b in self.bl:
            b.runner = make(b)
            b.runner.padded = True
            b.runner.on_card = True  # _kept reduces raw on the card; only the frame comes back
            if not hasattr(b.runner.ground, "seed_near"):
                raise ValueError("the block's ground needs seed_near (neighbour blocks' seed, gated by the year)")
        r = self.bl[0].runner
        r._landing = jax.jit(functools.partial(_landing, r.model))
        for b in self.bl[1:]:  # same shapes and settings: compile once (gcell and the layout are arguments)
            b.runner._scan, b.runner._scan_c, b.runner._scan_batch = r._scan, r._scan_c, r._scan_batch
            b.runner._landing = r._landing
            b.runner._edits_checked = True  # the first block's check holds for them all
        p = r.model.live(r.params)
        self.taxa = list(r.model.taxa)
        self.seed_m2, self.h_mat = np.asarray(p["seed_m2"]), np.asarray(p["h_mat"])
        if r.model.K is None:
            raise ValueError("dispersal is 'none': seed from edges, neighbour blocks and founders would never leave its cell")
        self.K = np.asarray(r.model.K)  # (T, 2R+1, 2R+1), local kernel
        # rooks' hops at their share of the crop, buried only in the open where they land; model.K holds the rest
        self.K_rook = None if r.model.K_rook is None else np.asarray(r.model.K_rook) * np.asarray(r.model.rook_share)[:, None, None]
        self.support = r.cfg.support_m
        self.far = far
        # far_q: recruits per far seed landed, by way of travel; a taxon's own key overrides its way's
        # tree: a far seed that takes is one young tree, on its stand's patch with chance patch over ground | weighted: always on
        # the patch, counting for one tree in shade, seed, death and telling (n = patch over ground) | seed: FOUNDER_SEED over the square for a period
        if founder not in ("tree", "weighted", "seed"):
            raise ValueError("founder: tree | weighted | seed")
        self.founder = founder
        self.q = np.array([far_q.get(t, far_q.get(TRAVEL.get(t, "wind"), 0.0)) for t in self.taxa]) if far else np.zeros(len(self.taxa))
        if far and r.cfg.establishment == "counted_young":  # one number a kind: a far seed takes as the kind's own seed does, young_m2 over its crop
            ym = np.asarray(r.model.params0["young_m2"], float)
            on = np.array([t in FAR_SEEDS_YOUNG for t in self.taxa]) & (self.seed_m2 > 0)  # kinds far_q gives by travel keep it
            self.q = self.q * np.where(on, np.array([FAR_SEEDS_YOUNG.get(t, 1.0) for t in self.taxa]) * ym / np.where(on, self.seed_m2, 1.0), 1.0)
        # far seed counted from the counted crop (rates.counted_crop), as far_q's shares and seeds a young tree are counted
        # seed; 1 where the model's own crop already is the counted one
        counted = r.cfg.establishment in ("counted_seed", "counted_young") or far_crop == "model"
        self.far_crop = np.ones(len(self.taxa)) if counted else rates.counted_crop(self.taxa, self.seed_m2) / np.where(self.seed_m2 > 0, self.seed_m2, 1.0)
        if far:
            groups = {m: far_kernel(far, *ab, cell_m, self.support, far_km, (NY - 1, None if wrap_x else NX - 1)) for m, ab in FAR_GROUPS[far].items()}
            self.Kfar = [groups[FAR_MODE.get(t, "wind")] for t in self.taxa]
        T = len(self.taxa)
        self.far_outer = None  # year -> (NY, NX, T): far seeds a year landing on each cell from an outer run's trees, its counted crop in
        self.P = np.zeros((NY, NX, T))  # seeds leaving each cell per year, from the last period's end: set (far founders' chance)
        self.P_mean = np.zeros((NY, NX, T))  # the last period's mean year of P, for a finer run inside this one
        self.Pn = np.zeros((NY, NX, T))  # and what ripe crowns would set in a seed year (neighbours', gated where it lands)
        self.events = []
        self._main = threading.current_thread()
        self.timing = {}  # seconds by part, summed over the run; with "not clocked" they add up to the whole of run()
        one = threading.Lock()  # a block's first state reads the ground too, and grounds may share one that keeps years
        for b in self.bl:
            g = b.runner.ground
            read = g.forcing

            def timed(years, read=read):
                t = time.perf_counter()
                with one:
                    out = read(years)
                self._tick("ground forcing", t, self.timing if threading.current_thread() is self._main else self.beside)
                return out

            g.forcing = timed

    @staticmethod
    def _found(r, st, fm, rng, year=0, seed=0, weighted=False, compiled=True):
        """fm (ny, nx, T) young trees of each founding taxon landing in a square, each in a stand drawn by its share of
        the square (rng); one falling on water, treeless ground or off the land is lost. With patch_m2, one lands on its
        stand's patch with chance patch over ground, so the stems the patch speaks for keep the founders' mean; weighted, it
        always lands and counts for one tree (n = patch over ground). compiled: single trees in _sow, the same answer."""
        cfg = getattr(r.model, "cfg", None)
        frac = np.clip(np.asarray(st["frac"], np.float64), 0, None)
        ok = (frac > 0) & (np.asarray(r.model.treeless) == 0)
        pv = np.concatenate([frac, np.clip(1 - frac.sum(-1, keepdims=True), 0, None)], -1)
        pv /= pv.sum(-1, keepdims=True)
        dt, landed = {k: v.dtype for k, v in st.items()}, np.zeros((*frac.shape, fm.shape[-1]))
        single = getattr(cfg, "representation", None) == "individuals" and not cfg.cohort_sizes
        if single and compiled:
            share = np.ones_like(frac)
            if cfg.patch_m2 is not None:
                share = np.minimum(1.0, 1.0 / np.maximum(np.asarray(r.model.speaks(jnp.asarray(frac))), 1e-12)) * ok
            draws = np.zeros((3, *frac.shape, fm.shape[-1]))  # there, new, rest by kind, on the host: none of them reads the trees
            for t in np.flatnonzero(fm.reshape(-1, fm.shape[-1]).any(0)):
                stems = rng.multinomial(fm[..., t].astype(np.int64), pv)[..., :-1] * ok
                there = new = stems
                e = np.zeros_like(frac)
                if cfg.patch_m2 is not None:
                    there = new = rng.binomial(stems, share)
                    if weighted:
                        e = stems * share
                        new = np.floor(e)
                        e = e - new
                draws[..., t] = there, new, e
            # only the stands where one lands, SOW_STANDS at a time
            w = np.nonzero(draws.any((0, -1)))
            if not len(w[0]):
                return st
            if odd := [k for k, v in st.items() if v.shape[: st["n"].ndim] == st["n"].shape and k not in TREE_FIELDS]:
                raise ValueError(f"_sow sets no {odd}: a founder would keep the dead tree's")
            if not hasattr(r, "_sowing"):
                r._sowing = jax.jit(_sow, donate_argnums=0)
            g = getattr(r, "gcell", None)
            g = np.arange(int(np.prod(frac.shape[:-1])), dtype=np.uint32).reshape(frac.shape[:-1]) if g is None else np.asarray(g)
            st = {k: jnp.copy(v) for k, v in st.items()}  # given up to the planting, batch after batch
            for i in range(0, len(w[0]), SOW_STANDS):
                at = tuple(x[i : i + SOW_STANDS] for x in w)
                pad = (0, SOW_STANDS - len(at[0]))
                there, new, e = (jnp.asarray(np.pad(d[at], (pad, (0, 0))), st["n"].dtype) for d in draws)
                past = tuple(jnp.asarray(np.pad(x, pad, constant_values=n)) for x, n in zip(at, frac.shape))
                st = r._sowing(st, past, jnp.asarray(np.pad(at[-1], pad)), jnp.asarray(np.pad(g[at[:-1]], pad)), there, new, e, FOUNDER_H, jnp.uint32(seed), jnp.uint32(year),
                                  r.model._d0_rec if FOUNDER_H == rates.H0 else 0.0)
            return st
        for t in np.flatnonzero(fm.reshape(-1, fm.shape[-1]).any(0)):
            stems = rng.multinomial(fm[..., t].astype(np.int64), pv)[..., :-1] * ok
            share, e = np.ones_like(frac), None
            if getattr(cfg, "patch_m2", None) is not None:
                share = np.minimum(1.0, 1.0 / np.maximum(np.asarray(r.model.speaks(jnp.asarray(frac))), 1e-12)) * ok
                bins = getattr(cfg, "representation", None) == "bins"
                here = None if bins else np.asarray(jnp.where(st["tx"] == t, jnp.maximum(st["n"], 0), 0).sum(-1) >= 1)
                if weighted and not bins:  # a kind new to the patch: whole patch trees, then one slot for the rest; one already there: thinned
                    e = np.where(here, 0.0, stems * share)
                    stems = np.where(here, rng.binomial(stems, share), np.floor(e))
                    e = e - np.floor(e)
                elif not weighted:
                    stems = rng.binomial(stems, share)
            if not stems.any() and (e is None or not e.any()):
                continue
            if getattr(cfg, "representation", None) == "bins":
                landed[..., t] = stems * share if weighted else stems
                continue
            def plant(st, stems):
                return r.model.plant(st, int(t), stems, FOUNDER_H, gcell=getattr(r, "gcell", None), seed=seed, year=year)  # noqa: B023
            if stems.any():
                st, _ = plant(st, jnp.asarray(stems, st["n"].dtype))
            if e is not None and e.any():
                before = st["n"]
                st, _ = plant(st, jnp.asarray(e > 0, st["n"].dtype))
                put = (st["n"] > 0) & (before <= 0)
                st = st | {"n": jnp.where(put, jnp.asarray(e, st["n"].dtype)[..., None], st["n"])}
            st = {k: v.astype(dt[k]) if k in dt else v for k, v in st.items()}
        if landed.any():
            if not hasattr(r, "_landing"):
                r._landing = jax.jit(functools.partial(_landing, r.model))
            st = r._landing(st, jnp.asarray(landed, st["n"].dtype), landed.any(tuple(range(landed.ndim - 1))))
        return st

    def _tick(self, part, t0, into=None):
        into = self.timing if into is None else into
        into[part] = into.get(part, 0.0) + time.perf_counter() - t0

    @staticmethod
    def _drowned(r, start):
        """Whether the block has no stand to step in the year `start`."""
        frac = np.asarray(r.ground.forcing(range(start, start + 1))["site_fraction"][0])
        return not ((frac > 0) & (np.asarray(r.model.treeless) == 0)).any()

    def _cut(self, r, yrs):
        """In the thread: a block's fields for the period as its runner takes them, or None if it is drowned. The precision is set for each thread apart."""
        if self._drowned(r, yrs.start):
            return None
        with jax.enable_x64(r.cfg.dtype != "float32"):
            return r.forcing(yrs)

    def _seeds_out(self, b, raw, what="seeds"):
        """Seeds per year leaving each cell of a block: set (seeds), or what ripe crowns would set in a seed year (could)."""
        return raw[..., RAW.index(what)].sum(-2)  # (ny, nx, C, T) -> (ny, nx, T)

    def _inflow(self, period):
        """Per block, seeds/m2/yr arriving from outside it: (far founders, local kernel across its edges as a seed year's,
        rooks' across its edges, or None without rooks)."""
        T = len(self.taxa)
        far_mask = np.zeros((self.NY, self.NX, T), bool)
        far_n = np.zeros((self.NY, self.NX, T))
        if self.far:
            q = self.q
            u = keyed_uniform(self.seed, period, far_mask.shape)
            beyond = None if self.far_outer is None else np.asarray(self.far_outer(period * self.period_len))
            for t in range(T):
                if self.P[..., t].any() or beyond is not None and beyond[..., t].any():
                    E = np.maximum(fftconv(self.P[..., t], self.Kfar[t], self.wrap_x), 0) * self.far_crop[t] * q[t] * self.period_len
                    if beyond is not None:
                        E = E + beyond[..., t] * q[t] * self.period_len
                    far_n[..., t] = np.floor(E) + (u[..., t] < E - np.floor(E))  # founders, E on average, whatever the square's size
                    far_mask[..., t] = far_n[..., t] > 0
        self.far_mask, self.far_n, self.far_period = far_mask, far_n, period
        out = []
        for b in self.bl:
            far = far_mask[b.y0 : b.y0 + b.ny, b.x0 : b.x0 + b.nx].astype(np.float32) * (FOUNDER_SEED if getattr(self, "founder", "tree") == "seed" else 0.0)
            s = np.zeros_like(far)
            rook = None if self.K_rook is None else np.zeros_like(far)
            if self.K is not None:
                R = self.K.shape[-1] // 2
                ys, ye = max(b.y0 - R, 0), min(b.y0 + b.ny + R, self.NY)
                if self.wrap_x:
                    xs = b.x0 - R
                    P = np.take(self.Pn[ys:ye], np.arange(xs, b.x0 + b.nx + R) % self.NX, axis=1)
                    P[b.y0 - ys : b.y0 - ys + b.ny, R : R + b.nx] = 0  # the block's own copies across the seam stay: there they are outside
                else:
                    xs = max(b.x0 - R, 0)
                    P = self.Pn[ys:ye, xs : min(b.x0 + b.nx + R, self.NX)].copy()
                    P[b.y0 - ys : b.y0 - ys + b.ny, b.x0 - xs : b.x0 - xs + b.nx] = 0  # only seed from outside the block
                if P.any():
                    landed = np.stack([fftconv(P[..., t], self.K[t]) for t in range(T)], -1)
                    s = s + landed[b.y0 - ys : b.y0 - ys + b.ny, b.x0 - xs : b.x0 - xs + b.nx] / self.cell_m**2
                    if rook is not None:
                        landed = np.stack([fftconv(P[..., t], self.K_rook[t]) for t in range(T)], -1)
                        rook = rook + landed[b.y0 - ys : b.y0 - ys + b.ny, b.x0 - xs : b.x0 - xs + b.nx] / self.cell_m**2
            out.append((far, s.astype(np.float32), None if rook is None else rook.astype(np.float32)))
        return out

    def _packed(self, st):
        """A waiting block's state on the host with only its occupied stands."""
        if self.state_copy == "kept" and st is not None:
            n = len(st["idx"])
            return st | {"fields": {k: np.asarray(jax.device_get(v))[: n if k in st["led"] else None] for k, v in st["fields"].items()}}
        return pack(st if self.state_copy == "compact" else jax.device_get(st))

    def save(self, path, year):
        """Everything a run needs to take up again at year."""
        tmp = Path(str(path) + ".tmp")
        water = None
        if self.water is not None:  # named by year and written first: a crash before the swap leaves the last pair whole
            water = Path(f"{path}.water.{year}")
            self.water.save(water, year)
        with open(tmp, "wb") as fh:  # packed, and swapped in whole, so a crash mid-write leaves the last state
            pickle.dump({"year": year, "P": self.P, "Pn": self.Pn, "states": [self._packed(b.state) for b in self.bl],
                         "seed": self.seed, "grass": self.grass, "hist": [b.runner.hist() for b in self.bl],
                         "water": None if water is None else water.name}, fh, protocol=5)
        os.replace(tmp, path)
        if water is not None:
            self._water_files = [f for f in self._water_files if f != water] + [water]
            for old in self._water_files[:-2]:  # keep the last pair
                old.unlink(missing_ok=True)
            self._water_files = self._water_files[-2:]

    def load(self, path) -> int:
        """Take up a saved run; returns the year to start from."""
        with open(path, "rb") as fh:
            d = pickle.load(fh)
        if len(d["states"]) != len(self.bl) or d["seed"] != self.seed or d["P"].shape != self.P.shape:
            raise ValueError(f"{path}: saved for another layout or seed")
        if "hist" not in d:
            raise ValueError(f"{path}: saved without the weather's running means (before 2026-12-25); rerun it from the start")
        # Old National left blocks at zero by default. wold_national overrode
        # the block seed but saved zero, so replaying a nonzero arm fails above.
        if "grass" not in d:
            if self.bl[0].runner.cfg.browse != "off":
                raise ValueError(f"{path}: saved without grass for browsing; rerun it from the start")
            if self.seed != 0:
                raise ValueError(f"{path}: old blocks defaulted to seed zero; rerun it from the start")
        for b, h in zip(self.bl, d["hist"]):
            b.runner.take_hist(h)
        if (d.get("water") is None) != (self.water is None):
            raise ValueError(f"{path}: saved {'without' if d.get('water') is None else 'with'} the water's memory, taken up {'with' if self.water is not None else 'without'} a ground that keeps one")
        if self.water is not None:
            got = self.water.load(Path(path).parent / d["water"])
            if got != d["year"]:
                raise ValueError(f"{path}: the trees stand at {d['year']}, the water at {got}")
        self.grass = d.get("grass")
        self.P, self.Pn = d["P"], d.get("Pn", d["P"])
        for b, st in zip(self.bl, d["states"]):
            b.state = st if self.state_copy in ("compact", "kept") else unpack(st)
            if self.state_copy == "device":
                b.state = jax.device_put(b.state)
            b.continued = b.state is not None
        return d["year"]

    def run(self, years, period, on_frame=None, checkpoint=None, every=1000):
        """Run years in periods; on_frame(year_end, {name: (NY, NX, ...) array}) after each period; the state is saved
        to checkpoint each `every` years. Far founders are keyed by the period's index from year 0, so a run taken up
        again draws as the unbroken one would."""
        self.period_len = period
        T, whole, told = len(self.taxa), time.perf_counter(), sum(self.timing.values())
        for start in range(years.start, years.stop, period):
            yrs = range(start, min(start + period, years.stop))
            t = time.perf_counter()
            inflow = self._inflow(start // period)
            self._tick("seed between blocks and far", t)
            ba = np.zeros((self.NY, self.NX, T), np.float32)
            ca = np.zeros((self.NY, self.NX, T), np.float32)
            crowded = np.zeros(2)
            stems = np.zeros((self.NY, self.NX, T), np.float32)
            lost = np.zeros((len(CAUSES), self.NY, self.NX), np.float32)  # stems lost a year by cause, period mean
            lost_sp = np.zeros((len(BY_SPECIES), self.NY, self.NX, T), np.float32)
            lit = np.zeros((self.NY, self.NX, T), np.float32)  # with observe_light: crown area x light at the crowns
            floor = np.zeros((self.NY, self.NX), np.float32)  # floor light, mean over the cell's stands
            gap = np.zeros((self.NY, self.NX), np.float32)  # share of the cell's stand area open above GAP_H
            hmax = np.zeros((self.NY, self.NX), np.float32)
            browsing = self.bl[0].runner.cfg.browse != "off"
            obs_lit = bool(self.bl[0].runner.cfg.observe_light)
            capped = np.zeros((self.NY, self.NX, T), np.float32)
            split = {k: np.zeros((self.NY, self.NX, T), np.float32) for k in ("rec_open", "rec_under")} | {k: np.zeros((self.NY, self.NX), np.float32) for k in ("area_open", "area_under")} | {"area_door": np.zeros((self.NY, self.NX, T), np.float32)} if obs_lit else {}
            if browsing:  # yearly means over the period, per ha of land; bitten: share of growth within reach browsed off
                eaten, offered = np.zeros((self.NY, self.NX), np.float32), np.zeros((self.NY, self.NX), np.float32)
                grass, bitten = np.zeros((self.NY, self.NX), np.float32), np.zeros((self.NY, self.NX, T), np.float32)
                gr = None if self.grass is None else grass_round(self.grass, self.land, self.cell_m)
            pending = None
            for b, (far, s, rook) in zip(self.bl, inflow):  # all that a block's fields take from the others is known here
                g = b.runner.ground
                g.seed_add, g.seed_near = far, s
                b.runner.near = {} if rook is None else {"seed_near_rook": rook}
                if browsing:
                    g.add_fields = {} if gr is None else {"grass_round": gr[b.y0 : b.y0 + b.ny, b.x0 : b.x0 + b.nx]}
            coming = self._ahead.submit(self._cut, self.bl[0].runner, yrs) if self._ahead else None
            for i, b in enumerate(self.bl):
                r = b.runner
                sl = (slice(b.y0, b.y0 + b.ny), slice(b.x0, b.x0 + b.nx))
                if self._ahead:
                    t = time.perf_counter()
                    cut = coming.result()
                    self._tick("waiting for fields", t)
                    if i + 1 < len(self.bl):
                        coming = self._ahead.submit(self._cut, self.bl[i + 1].runner, yrs)
                if cut is None if self._ahead else self._drowned(r, start):
                    self.P[sl] = self.Pn[sl] = self.P_mean[sl] = 0.0
                    # The shared ground needs every block's crowns before the next period.
                    if r.cfg.observe == "stand":
                        cover = np.zeros((b.ny, b.nx, len(r.classes)), dtype=r.cfg.dtype)
                        r.ground.accept(yrs[-1], {"crown_cover": cover})
                    continue
                t = time.perf_counter()
                if b.state is None or self.state_copy == "device":
                    st = b.state
                elif self.state_copy in ("compact", "kept"):
                    st = jax.block_until_ready(compact_put(b.state))
                    b.state = None  # its squeezed rows need not lie beside the dense state while it steps
                else:
                    st = jax.block_until_ready(jax.device_put(b.state))
                self._tick("state to device", t)
                fm = self.far_n[sl]
                if self.founder in ("tree", "weighted") and fm.any():
                    t, f0 = time.perf_counter(), self.timing.get("ground forcing", 0.0)
                    rng = np.random.default_rng([self.seed, 7919, self.far_period, b.y0, b.x0])  # founders' stands
                    st = jax.block_until_ready(self._found(r, r.init_state(start) if st is None else st, fm, rng, start, self.seed, weighted=self.founder == "weighted"))
                    self._tick("far founders planted", t)
                    self.timing["far founders planted"] -= self.timing.get("ground forcing", 0.0) - f0
                t, f0 = time.perf_counter(), self.timing.get("ground forcing", 0.0)
                st, raw, st_area = r.run(yrs, seed=self.seed, state=st, continuing=b.continued, **({"fields": cut} if self._ahead else {}))
                b.continued = True
                st = jax.block_until_ready(st)
                if "tx" in st:  # single trees: how many stands have no free place, of how many
                    crowded += np.asarray(_crowded(st["n"], st["frac"], r.model.treeless))
                self._tick("steps (and runner)", t)
                self.timing["steps (and runner)"] -= self.timing.get("ground forcing", 0.0) - f0
                t = time.perf_counter()
                if self.state_copy == "device":
                    b.state = st
                elif self.state_copy in ("compact", "kept"):
                    b.state, st = compact_get(st, stay=self.state_copy == "kept"), None
                elif self._pool is not None:
                    if pending is not None:
                        pending[0].state = pending[1].result()
                    pending = (b, self._pool.submit(jax.device_get, st))
                else:
                    b.state = jax.device_get(st)
                self._tick("state to host", t)
                t = time.perf_counter()
                got = {k: np.asarray(v) for k, v in _kept(raw, st_area, browsing, obs_lit, jnp.asarray(1.0 - np.asarray(r.model.treeless), st_area.dtype),
                                                                  jnp.asarray(rates.est_threshold(r.params), st_area.dtype) if obs_lit else None, framed=r.frames).items()}
                dead = got["dead"]
                lost[(slice(None),) + sl] = np.moveaxis(dead.sum(-2), -1, 0)
                lost_sp[(slice(None),) + sl] = np.moveaxis(dead[..., [CAUSES.index(c) for c in BY_SPECIES]], -1, 0)
                self.P[sl], self.Pn[sl] = got["seeds"], got["could"]
                self.P_mean[sl] = got["seeds_mean"]
                ba[sl], ca[sl], stems[sl], lit[sl], floor[sl], gap[sl], hmax[sl] = (got[k] for k in ("ba", "ca", "stems", "lit", "floor", "gap", "hmax"))
                capped[sl] = got["capped"]
                for k_, v_ in split.items():
                    v_[sl] = got[k_]
                if browsing:
                    eaten[sl], offered[sl], grass[sl], bitten[sl] = (got[k] for k in ("eaten", "offered", "grass", "bitten"))
                self._tick("outputs", t)
            if pending is not None:
                t = time.perf_counter()
                pending[0].state = pending[1].result()
                pending = None
                self._tick("state to host", t)
            self.stands_full = crowded[0] / crowded[1] if crowded[1] else None  # at the period's end; None with classes
            frame = {"ba": ba, "ca": ca, "stems": stems, "hmax": hmax, "far": self.far_mask, "lost": lost, "lost_sp": lost_sp, "lit": lit, "floor": floor, "gap": gap, "capped": capped} | split
            if browsing:
                self.grass = grass
                used = grass_round(grass, self.land, self.cell_m) if gr is None else gr
                frame |= {"eaten": eaten, "offered": offered, "grass": grass, "bitten": bitten, "grass_round": used,
                          "browse_known": browse.known(used)}
            t = time.perf_counter()
            if on_frame is not None:
                on_frame(yrs.stop, frame)
            self._tick("frames written", t)
            t = time.perf_counter()
            if checkpoint is not None and yrs.stop % every == 0:
                self.save(checkpoint, yrs.stop)
            self._tick("state saved", t)
        self.timing["not clocked"] = self.timing.get("not clocked", 0.0) + time.perf_counter() - whole - (sum(self.timing.values()) - told)
