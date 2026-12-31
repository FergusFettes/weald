"""Seed dispersal kernels and the shift-and-add operator, untiled and tiled.

Each receiving cell sums its sources in one fixed offset order, whatever the tiling, so a tiled run
with an exact halo exchange equals the untiled run bit for bit.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax


def tent_kernel(density, r_lo: float, r_hi: float, res_m: float, radius: int) -> np.ndarray:
    """(2R+1)^2 share of seed from parents spread over one cell that lands in each cell, for a
    radial density (per m2) on r_lo < r <= r_hi; integrated against the cell-overlap tent
    (landsim trees/model.py, after TreeMig)."""
    r = np.geomspace(r_lo, r_hi, 1500)
    th = (np.arange(512) + 0.5) * 2 * np.pi / 512
    w = (density(r) * r * np.gradient(r))[:, None] * (2 * np.pi / th.size)
    zx = r[:, None] * np.cos(th)[None] / res_m
    zy = r[:, None] * np.sin(th)[None] / res_m
    out = np.zeros((2 * radius + 1,) * 2)
    if radius > 13:  # fine cells: each sample shared out among the four cells it touches, the same sum in one pass; coarse cells keep the sum below, bit for bit
        n = 2 * radius + 3
        x0, y0 = np.floor(zx).astype(int), np.floor(zy).astype(int)
        q = np.zeros(n * n)
        for di in (0, 1):
            for dj in (0, 1):
                a, b = x0 + di, y0 + dj
                on = (np.abs(a) <= radius + 1) & (np.abs(b) <= radius + 1)
                v = w * (1 - np.abs(zx - a)) * (1 - np.abs(zy - b))
                q += np.bincount(((a + radius + 1) * n + b + radius + 1)[on], v[on], n * n)
        q = q.reshape(n, n)[1:-1, 1:-1]
        return (q + q[::-1] + q[:, ::-1] + q[::-1, ::-1] + (q + q[::-1] + q[:, ::-1] + q[::-1, ::-1]).T) / 8  # every corner alike
    for i in range(radius + 1):
        for j in range(i + 1):
            lam = np.clip(1 - np.abs(zx - i), 0, None) * np.clip(1 - np.abs(zy - j), 0, None)
            v = (w * lam).sum()
            for a, b in {(i, j), (j, i), (-i, j), (i, -j), (-i, -j), (-j, i), (j, -i), (-j, -i)}:
                out[radius + a, radius + b] = v
    return out


DENSITIES = {
    # 2Dt with p = 1 (clark1999seed): mean distance (pi/2) u
    "two_dt": lambda u: lambda r: 1 / (np.pi * u * u) * (1 + r * r / (u * u)) ** -2,
    # exponential: mean distance 2a
    "exponential": lambda a: lambda r: np.exp(-r / a) / (2 * np.pi * a * a),
    # Gaussian with per-axis variance a^2 / 2
    "gaussian": lambda a: lambda r: np.exp(-(r * r) / (a * a)) / (np.pi * a * a),
}


@functools.cache
def _kernel(kind, u, cell_m, support_m, radius):
    k = tent_kernel(DENSITIES[kind](u), u * 1e-3, support_m, cell_m, radius)
    k = k / k.sum()
    k.setflags(write=False)
    return k


def kernels(kind: str, scales_m, cell_m: float, support_m: float, max_radius: int = 12):
    """(T, 2R+1, 2R+1) kernels truncated at support_m and renormalised. The max_radius cap holds only for cells of 1 km
    and more; finer cells reach the whole support, so near seed meets the far kernel at support_m."""
    radius = int(np.ceil(support_m / cell_m)) + 1
    radius = min(radius, max_radius) if cell_m >= 1000.0 else radius
    return np.stack([_kernel(kind, float(u), float(cell_m), float(support_m), radius) for u in np.atleast_1d(scales_m)]), radius


# birds' hops (librarian far-seed-shares-1.md): kinds, and the counted span (m) a carried nut is buried at
BIRD_HOPS = {"jay": (("oak", "hazel", "beech"), 200.0, 1200.0), "rook": (("oak",), 1000.0, 4000.0),
             "nutcracker": (("hazel",), 2000.0, 6000.0)}
BIRD_SHARE = {"low": 0.01, "high": 0.1}  # share of the crop carried and buried, a guess, ten times apart


def hop_kernel(r_lo, r_hi, cell_m, radius):
    """(2R+1)^2 share landing in each cell for seed buried evenly over the ring r_lo < r <= r_hi."""
    if r_hi > (radius + 0.5) * cell_m:
        raise ValueError(f"a hop to {r_hi:.0f} m is beyond the kernel's {radius} cells of {cell_m:.0f} m: raise support_m")
    k = tent_kernel(lambda r: np.full_like(r, 1.0 / (np.pi * (r_hi**2 - r_lo**2))), r_lo, r_hi, cell_m, radius)
    return k / k.sum()


def _pad(P, R, edges):
    """Pad the y, x axes (-3, -2) of (..., ny, nx, T)."""
    z = [(0, 0)] * (P.ndim - 3)
    if edges == "wrapped_y":  # a strip: wrapped across, closed along
        P = jnp.pad(P, z + [(0, 0), (R, R), (0, 0)])
        return jnp.pad(P, z + [(R, R), (0, 0), (0, 0)], mode="wrap")
    pw = z + [(R, R), (R, R), (0, 0)]
    return jnp.pad(P, pw, mode="wrap" if edges == "wrapped" else "constant")


def shift_add(Pp, K, ny, nx):
    """Pp: (..., ny + 2R, nx + 2R, T) padded sources; K: (T, 2R+1, 2R+1). Fixed offset order."""
    R = (K.shape[-1] - 1) // 2
    out = None
    for a in range(2 * R + 1):
        for b in range(2 * R + 1):
            if not np.any(K[:, a, b]):
                continue
            src = Pp[..., 2 * R - a : 2 * R - a + ny, 2 * R - b : 2 * R - b + nx, :]
            term = src * jnp.asarray(K[:, a, b])
            out = term if out is None else out + term
    return out


def _even_size(n):
    """The next even length with no factor over 7. At other lengths a graphics card's transform works kinds in pairs, and
    about 1e-7 of one kind's seed lands as its partner's."""
    while True:
        m = n
        for f in (2, 3, 5, 7):
            while m % f == 0:
                m //= f
        if n % 2 == 0 and m == 1:
            return n
        n += 1


def fft_add(Pp, K, ny, nx):
    """shift_add by FFT: the same sum, in rounding order of the transform; far cheaper for a wide kernel."""
    R = (K.shape[-1] - 1) // 2
    sy, sx = (_even_size(n + 2 * R) for n in Pp.shape[-3:-1])
    with jax.enable_x64(True):  # in single precision a lone tree's far seed drowns in the rounding of the woods' own
        Kf = jnp.asarray(np.fft.rfft2(np.asarray(K, "f8"), s=(sy, sx)))  # (T, sy, sx/2 + 1)
        x = lax.convert_element_type(jnp.moveaxis(Pp, -1, -3), jnp.float64)
        pad = [(0, 0, 0)] * (x.ndim - 2) + [(0, sy - x.shape[-2], 0), (0, sx - x.shape[-1], 0)]
        x = lax.fft(lax.pad(x, jnp.zeros((), x.dtype), pad), "RFFT", (sy, sx))
        # back in two steps: the card's own two-way inverse is rewritten after this block, in single precision, and fails
        x = jnp.swapaxes(lax.fft(jnp.swapaxes(x * Kf, -1, -2), "IFFT", (sy,)), -1, -2)
        full = lax.fft(x, "IRFFT", (sx,))[..., 2 * R : 2 * R + ny, 2 * R : 2 * R + nx]
        out = lax.convert_element_type(jnp.moveaxis(jnp.maximum(full, 0.0), -3, -1), Pp.dtype)
    near = Pp  # the transform's rounding, about 1e-16 of the most seed anywhere, lands on every cell: keep only cells with a source in reach
    for ax in (Pp.ndim - 3, Pp.ndim - 2):
        near = lax.reduce_window(near, -jnp.inf, lax.max, tuple(2 * R + 1 if i == ax else 1 for i in range(Pp.ndim)), (1,) * Pp.ndim, "VALID")
    return jnp.where(near > 0, out, 0.0)


def disperse(P, K, edges: str, method: str = "shift"):
    """P: (..., ny, nx, T) seeds per cell -> seeds landing per cell. method: shift (fixed offset order) | fft."""
    R = (K.shape[-1] - 1) // 2
    ny, nx = P.shape[-3], P.shape[-2]
    return (fft_add if method == "fft" else shift_add)(_pad(P, R, edges), K, ny, nx)


# ---- tiling --------------------------------------------------------------------------------------


def tile(a, nty: int, ntx: int, axis: int = 0):
    """Split spatial axes (axis, axis+1) of a into (nty*ntx, th, tw) at position axis."""
    a = np.asarray(a) if not isinstance(a, jnp.ndarray) else a
    s = a.shape
    ny, nx = s[axis], s[axis + 1]
    th, tw = ny // nty, nx // ntx
    a = a.reshape(s[:axis] + (nty, th, ntx, tw) + s[axis + 2 :])
    a = jnp.moveaxis(a, axis + 2, axis + 1) if isinstance(a, jnp.ndarray) else np.moveaxis(a, axis + 2, axis + 1)
    return a.reshape(s[:axis] + (nty * ntx, th, tw) + s[axis + 2 :])


def untile(a, nty: int, ntx: int, axis: int = 0):
    s = a.shape
    th, tw = s[axis + 1], s[axis + 2]
    a = a.reshape(s[:axis] + (nty, ntx, th, tw) + s[axis + 3 :])
    mv = jnp.moveaxis if isinstance(a, jnp.ndarray) else np.moveaxis
    a = mv(a, axis + 1, axis + 2)
    return a.reshape(s[:axis] + (nty * th, ntx * tw) + s[axis + 3 :])


def disperse_tiled(P, K, edges: str, nty: int, ntx: int):
    """P: (ntile, th, tw, T). Each tile receives a halo of width R from its neighbours (or the
    domain edge rule), then applies the same shift-and-add as the untiled operator."""
    R = (K.shape[-1] - 1) // 2
    _, th, tw, _ = P.shape
    Pg = _pad(untile(P, nty, ntx), R, edges)
    wins = [
        Pg[ty * th : ty * th + th + 2 * R, tx * tw : tx * tw + tw + 2 * R]
        for ty in range(nty)
        for tx in range(ntx)
    ]
    return shift_add(jnp.stack(wins), K, th, tw)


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


def infection_kernel(shape, cell_m, radius_km):
    """Prior for #113. Sample a Gaussian disk and a weak exponential tail at cell centres.
    A one-cell transect represents a uniform wood across its width. Keep the missing mass at the ends lost.
    """
    reach = tuple(n - 1 for n in shape)
    scale = radius_km * 1000
    tail = far_kernel("exppow", scale, 1, cell_m, scale, 2 * radius_km, reach)
    y, x = np.indices(tail.shape) - (np.array(tail.shape) // 2)[:, None, None]
    r = np.hypot(y, x) * cell_m
    near = DENSITIES["gaussian"](scale)(r) * cell_m**2
    # Prior: ten effective contacts per m²/ha, far density scaled down ten thousandfold.
    weight = np.where(r <= scale, near, np.where(r <= 2 * scale, 0.0001 * tail, 0))
    if 1 in shape:
        weight *= np.sqrt(np.pi) * scale / cell_m
    return 10 * weight
