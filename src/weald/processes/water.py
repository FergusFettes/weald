"""Two-layer monthly soil-water bucket (weald's own; ForClim's is one layer), shared by the ground's supplied run and
weald's tracked run, and the per-taxon soil-water index the drought response reads.

Layers: a top layer of TOP_M metres and a subsoil down to the soil depth, each holding AWC_PER_M mm
per metre. Rain fills the top layer and spills into the subsoil; drainage past the subsoil is lost.
Demand is met from the top layer first (up to TOP_DRAW of its store a month), then from the
subsoil (up to SUB_DRAW), so the subsoil holds water into summer that only deep roots reach. The
index reads the stores at the start of each month, before its rain.
"""

from __future__ import annotations

import numpy as np

AWC_PER_M = 150.0  # mm of available water per m of soil; a prior (loam)
TOP_M = 0.3  # top layer thickness, m; a prior
TOP_DRAW = 0.8  # share of the top layer's store that can be drawn in one month; a prior
SUB_DRAW = 0.4  # share of the subsoil's store that can be drawn in one month; a prior
GROW_T = 5.0  # months warmer than this form the growing season for the index


def capacities(depth, xp=np):
    d1 = xp.minimum(TOP_M, depth)
    return d1, AWC_PER_M * d1, AWC_PER_M * xp.maximum(depth - d1, 0.0)


def two_layer(pr, pet, depth, demand=1.0, xp=np):
    """pr, pet: (..., 12) mm; depth: (...) m; demand: (...) multiplier on pet.
    Returns (w1, w2) stores at the start of each month, (..., 12) each, from full stores in January."""
    _, c1, c2 = capacities(depth, xp)
    w1, w2 = c1 + 0 * pr[..., 0], c2 + 0 * pr[..., 0]
    o1, o2 = [], []
    for m in range(12):
        o1.append(w1)
        o2.append(w2)
        w1 = w1 + pr[..., m]
        spill = xp.maximum(w1 - c1, 0.0)
        w1 = w1 - spill
        w2 = xp.minimum(w2 + spill, c2)
        d = demand * pet[..., m]
        t1 = xp.minimum(d, TOP_DRAW * w1)
        t2 = xp.minimum(d - t1, SUB_DRAW * w2)
        w1, w2 = w1 - t1, w2 - t2
    return xp.stack(o1, -1), xp.stack(o2, -1)


def soil_water_index(w1, w2, depth, root, tas, pet, pr, xp=np):
    """Growing-season mean of min(1, supply / demand). Supply is the month's rain plus what the
    taxon's roots can draw from the stores at the start of the month: the top layer's draw, and the
    subsoil's in proportion to the share of it the roots reach. Deeper roots on deeper soil see more.

    w1, w2: (..., C, 1, 12) stores; depth: (..., C, 1); root: (T,) m; tas, pet, pr: (..., 1, 1, 12).
    Returns (..., C, T) in 0..1; 1 where there is no growing season."""
    d1, _, _ = capacities(depth, xp)
    reach = xp.clip((root - d1) / xp.maximum(depth - d1, 1e-6), 0.0, 1.0)[..., None]
    supply = pr + TOP_DRAW * w1 + reach * SUB_DRAW * w2
    rel = xp.minimum(1.0, supply / xp.maximum(pet, 1e-9))
    grow = tas > GROW_T
    ng = grow.sum(-1)
    return xp.where(ng > 0, (rel * grow).sum(-1) / xp.maximum(ng, 1), 1.0)


def top_fraction(w1, depth, tas, xp=np):
    """Growing-season mean of the top layer's store as a fraction of its capacity: the quantity
    LPJ-GUESS compares drought_tolerance with (awcont of its 0-0.5 m layer; here the TOP_M layer).
    w1: (..., C, 12); depth: (..., C, 1); tas: (..., 1, 12). Returns (..., C); 1 with no season."""
    _, c1, _ = capacities(depth, xp)
    rel = w1 / xp.maximum(c1, 1e-9)
    grow = tas > GROW_T
    ng = grow.sum(-1)
    return xp.where(ng > 0, (rel * grow).sum(-1) / xp.maximum(ng, 1), 1.0)
