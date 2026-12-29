"""Counter-based draws keyed by (seed, year, global cell, process, element).

No generator state is carried, so a draw does not depend on batching, tiling or the order stands
are visited in. The hash is landsim's (`trees/model.py: hash_at`), with a second round for the
element within a cell so that cell ids and element ids never share an integer range.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

GOLD = 0x9E3779B1
CLASS_MULT = 0x517CC1B7


def _fmix(x):
    x = x ^ (x >> 16)
    x = x * jnp.uint32(0x85EBCA6B)
    x = x ^ (x >> 13)
    x = x * jnp.uint32(0xC2B2AE35)
    return x ^ (x >> 16)


def cell_hash(gcell, seed, year, proc: int):
    """uint32 per cell. gcell: uint32 array of global cell ids; seed, year may be traced."""
    seed_word = jnp.asarray(seed).astype(jnp.uint32) * jnp.uint32(0x27D4EB2F)
    x = gcell.astype(jnp.uint32) * jnp.uint32(GOLD) ^ seed_word
    x = x ^ (jnp.asarray(year).astype(jnp.uint32) * jnp.uint32(0x85EBCA77))
    x = x ^ jnp.uint32(proc * 0xC2B2AE3D & 0xFFFFFFFF)
    return _fmix(x)


def element_hash(ch, n_elem_shape: tuple[int, ...]):
    """uint32 draws of shape ch.shape + n_elem_shape, one per element within each cell.

    The leading axis of n_elem_shape (site class) is mixed independently of the trailing axes'
    size, so changing the slot count leaves every (class, slot) draw unchanged."""
    if not n_elem_shape:
        return _fmix(ch ^ _fmix(jnp.uint32(0x165667B1)))
    c_len, inner = n_elem_shape[0], n_elem_shape[1:]
    n = 1
    for s in inner:
        n *= s
    cls = jnp.arange(c_len, dtype=jnp.uint32).reshape((c_len,) + (1,) * len(inner))
    c_mix = _fmix(cls * jnp.uint32(CLASS_MULT))
    e = jnp.arange(n, dtype=jnp.uint32).reshape(inner)
    e_mix = _fmix(e * jnp.uint32(GOLD) + jnp.uint32(0x165667B1))
    c = ch.reshape(ch.shape + (1,) * len(n_elem_shape))
    return _fmix(c ^ c_mix ^ e_mix)


def element_hash_cls(ch, cls, inner: tuple[int, ...]):
    """element_hash(ch, (C,) + inner) restricted to the classes in cls: ch (S,), cls (S, 1) ->
    (S, 1) + inner, equal to the dense draws at those (cell, class) stands."""
    n = 1
    for s in inner:
        n *= s
    c_mix = _fmix(cls.astype(jnp.uint32).reshape(cls.shape + (1,) * len(inner)) * jnp.uint32(CLASS_MULT))
    e = jnp.arange(n, dtype=jnp.uint32).reshape(inner)
    e_mix = _fmix(e * jnp.uint32(GOLD) + jnp.uint32(0x165667B1))
    c = ch.reshape(ch.shape + (1,) * (len(inner) + 1))
    return _fmix(c ^ c_mix ^ e_mix)


def uniform(h):
    """uint32 -> float64 in (0, 1)."""
    return ((h >> 8).astype(jax.dtypes.canonicalize_dtype(jnp.float64)) + 0.5) * (1.0 / (1 << 24))  # exact in float32 too


def sround(x, h):
    """Stochastic rounding: an integer with mean x (landsim's whole-stem rounding)."""
    f = x - jnp.floor(x)
    return jnp.floor(x) + (uniform(h) < f)


def _keys(h):
    kd = jnp.stack([h.ravel(), _fmix(h.ravel() ^ jnp.uint32(0x5BD1E995))], -1)
    return jax.random.wrap_key_data(kd, impl="threefry2x32")


def binomial(n, p, h):
    """Binomial(n, p) keyed by the element hashes h (same shape as n)."""
    n, p = jnp.broadcast_arrays(n, p)
    out = jax.vmap(lambda k, a, b: jax.random.binomial(k, a, b))(_keys(h), n.ravel(), jnp.clip(p, 0, 1).ravel())
    return jnp.where(n > 0, out.reshape(n.shape), 0.0)


def poisson(lam, h):
    out = jax.vmap(lambda k, a: jax.random.poisson(k, a))(_keys(h), lam.ravel())
    return out.reshape(lam.shape).astype(lam.dtype)
