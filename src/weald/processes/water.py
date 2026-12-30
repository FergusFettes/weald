"""Two-layer monthly soil-water bucket (weald's own; ForClim's is one layer), shared by the ground's supplied run and
weald's tracked run, and the per-taxon soil-water index the drought response reads.

Layers: a top layer of TOP_M metres and a subsoil down to the soil depth, each holding AWC_PER_M mm
per metre. Rain fills the top layer and spills into the subsoil; drainage past the subsoil is lost.
Demand is met from the top layer first (up to TOP_DRAW of its store a month), then from the
subsoil (up to SUB_DRAW), so the subsoil holds water into summer that only deep roots reach. The
index reads the stores at the start of each month, before its rain.
"""

from __future__ import annotations

import math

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


# ---- ForClim's water balance (Huber 2019 ch. 2 eqs. 1-9; Bugmann 1996 p. 2061) -------------------------

TM_CW = 120.0  # maximum evapotranspiration from a saturated soil, mm/month (kCw 12 cm)
TM_ICPT = 0.3  # fraction of precipitation intercepted (kIcpt)
TM_DTT = 5.5  # development threshold temperature: months counted in the drought index, C
# bugmann1994ecology eq. 3.72 and Tab. 3.9: degree days from monthly means, plus the days above 5.5 C that a month's
# spread around its mean adds (most in months near the threshold)
DD_DAYS = 30.5
DD_CORR = ((-20, 0), (-10, 0), (-5, 1.28), (-2.5, 3.3), (0, 8.52), (2.5, 22.02), (5.24, 62.56), (7.5, 39.0),
           (10, 23.12), (12.5, 13.71), (16.11, 6.45), (17.5, 9.76))


def forclim_degree_days(tas, xp=np):
    """tas (..., 12) monthly mean C -> ForClim 1994 degree days above 5.5 C (...)."""
    t, c = xp.asarray([a for a, _ in DD_CORR], float), xp.asarray([b for _, b in DD_CORR], float)
    return (xp.maximum(tas - TM_DTT, 0.0) * DD_DAYS + xp.interp(tas, t, c)).sum(-1)
T_SNOW, T_RAIN = -1.0, 3.0  # all snow at or below, all rain at or above, C
MELT_ALPHA = 0.5  # snowmelt coefficient, mm per degree-day
MELT_RULES = ("forclim", "degree_days")
MELT_OPEN, MELT_SHADE = 3.51, 1.6  # mm per degree-day over 0 C in the open, and less per unit canopy cover
DAY_SPREAD = 2.7  # C, daily means round the month's mean


def _erfc(x, xp):
    if xp is np:
        return np.vectorize(math.erfc, otypes=[float])(x)
    import jax.scipy.special

    return jax.scipy.special.erfc(x)


def thaw(t, canopy=0.0, rule="forclim", xp=np):
    """Snow a month at mean temperature t can melt, mm. forclim: MELT_ALPHA over T_SNOW on the month's mean, all of it
    from TM_DTT. degree_days: a measured rate over 0 C on days spread normally round the month's mean."""
    if rule == "forclim":
        return xp.where(t < TM_DTT, xp.maximum(MELT_ALPHA * (t - T_SNOW) * 30.5, 0.0), xp.inf) + 0.0 * canopy
    if rule != "degree_days":
        raise ValueError(f"unknown melt rule {rule!r}; choose from {MELT_RULES}")
    z = t / DAY_SPREAD
    warm = DAY_SPREAD * xp.exp(-(z**2) / 2) / math.sqrt(2 * math.pi) + DAY_SPREAD * z * _erfc(-z / math.sqrt(2), xp) / 2
    return (MELT_OPEN - MELT_SHADE * canopy) * xp.maximum(warm, 0.0) * 30.5
MONTH_LEN = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], float)
# Thornthwaite & Mather sunlight correction lp by month (days and day length), 45-50 N, from LINKAGES
# SUBROUTINE MOIST (Pastor & Post 1985 ORNL/TM-9519 p. 77); ForClim holds lp constant poleward of 50 N
# (Huber 2019 ch. 2 App. S2 p. 107).
CLAT = np.array([
    [.80, .81, 1.02, 1.13, 1.28, 1.29, 1.31, 1.21, 1.04, .94, .79, .75],
    [.79, .81, 1.02, 1.13, 1.29, 1.31, 1.32, 1.22, 1.04, .94, .79, .74],
    [.77, .80, 1.02, 1.14, 1.30, 1.32, 1.32, 1.22, 1.04, .93, .78, .73],
    [.76, .80, 1.02, 1.14, 1.31, 1.33, 1.34, 1.23, 1.05, .93, .77, .72],
    [.75, .79, 1.02, 1.14, 1.32, 1.34, 1.35, 1.24, 1.05, .93, .76, .71],
    [.74, .78, 1.02, 1.15, 1.33, 1.36, 1.37, 1.25, 1.06, .92, .76, .70],
])
CLAT_LAT0 = 45


def sunlight(lat, xp=np):
    """lp (..., 12) at the nearest whole degree, 45-50 N; held at 50 N poleward, as ForClim. South of 44.5 N (and the
    southern hemisphere) the table does not apply and numpy callers get an error."""
    if xp is np and np.any(np.round(np.asarray(lat)) < CLAT_LAT0):
        raise ValueError(f"Thornthwaite sunlight table covers {CLAT_LAT0}-50 N; got latitude {np.min(lat)}")
    k = xp.clip(xp.round(lat) - CLAT_LAT0, 0, len(CLAT) - 1).astype(int)
    return xp.asarray(CLAT)[k]


def thornthwaite(tas, lat, xp=np):
    """Monthly PET, mm: 16 lp (10 T / I)^a with I = sum (T/5)^1.514 and T clipped at 0 (Huber 2019 ch. 2 eq. 9;
    constants as LINKAGES MOIST, Pastor & Post 1985 p. 78)."""
    t = xp.maximum(tas, 0.0)
    I = ((t / 5.0) ** 1.514).sum(-1, keepdims=True)  # noqa: E741
    a = 6.75e-7 * I**3 - 7.71e-5 * I**2 + 1.792e-2 * I + 0.49239
    return xp.where(I > 0, 16.0 * sunlight(lat, xp) * (10 * t / xp.maximum(I, 1e-9)) ** a, 0.0)


DRAW_RULES = ("forclim", "stabilize", "full_access")


def _forclim_step(w, kbs, available, d, xp, limit=TM_CW, stabilize=False, full_access=False):
    draw = limit if full_access else limit * w / xp.maximum(kbs, 1e-9)
    if stabilize:
        # With steady inflow I, draw equals I at W* = I kBS / limit.
        # When limit > kBS the explicit step overshoots W*. Stop there,
        # so the step can still spend incoming water even if it starts dry.
        inflow = xp.maximum(available - w, 0.0)
        balanced = w + inflow * (1 - kbs / limit)
        draw = xp.where(kbs < limit, xp.minimum(balanced, limit), draw)
    e = xp.minimum(draw, xp.minimum(d, available))
    return xp.minimum(available - e, kbs), e


def forclim_bucket(pr, pet, tas, kbs, years=2, xp=np, melt="forclim", *, steps=1, stabilize=False, full_access=False, draw=None):
    """ForClim's one-layer monthly bucket. pr, pet, tas: (..., years, 12) for the previous and this year;
    kbs: (...) bucket size, mm. Starts full, carries the store and the snow pack across years (Bugmann 1996:
    the previous December's moisture starts the year) and returns this year's 1 - uDrAn as an index:
    sum E / sum D over months with T >= TM_DTT, 1 where there are none.
    Experimental steps split liquid input, demand and maximum draw equally
    after monthly snow accounting. draw selects one of DRAW_RULES (forclim,
    stabilize, full_access) as an alternative to the boolean flags. stabilize
    limits overshoot in small stores; even then, deeper soils can score lower
    in cold climates. full_access instead lets roots draw all available water
    up to the step limit."""
    if draw is not None:
        if draw not in DRAW_RULES:
            raise ValueError(f"unknown draw rule {draw!r}; choose from {DRAW_RULES}")
        if stabilize or full_access:
            raise ValueError("pass draw or stabilize/full_access, not both")
        stabilize, full_access = draw == "stabilize", draw == "full_access"
    elif stabilize and full_access:
        raise ValueError("choose either stabilize or full_access")
    if steps < 1:
        raise ValueError("steps must be positive")
    w = kbs + 0 * pr[..., 0, 0]
    snow = 0 * w
    for y in range(years):
        e_sum, d_sum = 0 * w, 0 * w
        for m in range(12):
            p, t, pt = pr[..., y, m], tas[..., y, m], pet[..., y, m]
            pi = TM_ICPT * p
            frac_snow = xp.clip((T_RAIN - t) / (T_RAIN - T_SNOW), 0.0, 1.0)
            psnow = (p - pi) * frac_snow
            melted = xp.minimum(thaw(t, 0.0, melt, xp), snow)
            snow = snow + psnow - melted
            d = xp.maximum(pt - pi, 0.0)
            if steps == 1:
                available = xp.maximum(w + p - pi - psnow + melted, 0.0)
                w, e = _forclim_step(w, kbs, available, d, xp, stabilize=stabilize, full_access=full_access)
            else:
                inflow = (p - pi - psnow + melted) / steps
                e = 0
                supplied = True
                for _ in range(steps):
                    w, used = _forclim_step(w, kbs, w + inflow, d / steps, xp, TM_CW / steps, stabilize, full_access)
                    e = e + used
                    supplied = supplied & (used == d / steps)
                e = xp.where(supplied, d, xp.minimum(e, d))
            on = t >= TM_DTT
            e_sum, d_sum = e_sum + e * on, d_sum + d * on
    return xp.where(d_sum > 0, e_sum / xp.maximum(d_sum, 1e-9), 1.0)


def annual_supply_index(w1, w2, depth, root, tas, pet, pr, xp=np):
    """sum min(PET, supply) / sum PET over months with T >= TM_DTT; supply as in soil_water_index."""
    d1, _, _ = capacities(depth, xp)
    reach = xp.clip((root - d1) / xp.maximum(depth - d1, 1e-6), 0.0, 1.0)[..., None]
    supply = pr + TOP_DRAW * w1 + reach * SUB_DRAW * w2
    on = tas >= TM_DTT
    s = (xp.minimum(supply, pet) * on).sum(-1)
    d = (pet * on).sum(-1)
    return xp.where(d > 0, s / xp.maximum(d, 1e-9), 1.0)
