"""Ground layer, simple level: live and dead mass per stand and kind, stepped monthly inside the tree year.

Monthly growth = G x share(month) x light x water x wetness x soil x A, where A is the light caught by the standing
leaf over that caught by the same kind ungrazed on the same ground (wights' rule; the ungrazed pool runs alongside).
Kinds are data (taxa/data/ground4.yaml)."""

from __future__ import annotations

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import yaml

from . import rates

K_A = 0.6  # extinction for the light standing leaf catches (wights standin.py _growth); prior
K_COVER = 0.5  # cover = 1 - exp(-K_COVER LAI), and shading of lower kinds by taller ones; prior
COVER_MIN = 0.05  # cover below which height is taken at this cover; prior
MONTH_DAYS = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
FIELDS = ("live", "dead", "growth", "to_dead", "decayed", "lai", "cover", "height", "digest_live", "digest_dead", "age")
MONTHLY = ("grow", "loss", "decay", "digest_live", "digest_dead")
SCALAR = ("g", "arrive", "kla", "alpha_min", "wl_tol", "wet_need", "ellenberg_r", "ntol", "sla", "stubble", "life", "fresh", "tier",
          "bulk_density", "fine_fuel", "burn_live", "burn_dead", "est_block", "k_light", "light_open", "warm_lo", "warm_hi",
          "spread_m", "leave_live")
STATE = ("gl_live", "gl_dead", "gl_age", "gl_ref", "gl_ref_age", "gl_here", "gl_month", "gl_floor", "gl_est")
DATA = Path(__file__).resolve().parent.parent / "taxa" / "data"


# Traits a kind may leave out: k_light 0 takes ForClim's curve by kla; else growth L'(1 + k)/(L' + k), L' = min(L / light_open, 1)
# warm_lo, warm_hi: growth times clip((gdd5 - lo) / (hi - lo), 0, 1), off when hi is 0; spread_m: a front's metres a year, so a
# kind absent from a stand arrives with chance spread_m / cell side in place of arrive (0: arrive); leave_live: a kind whose live
# mass at the year's turn is under this (kg DM/ha) has gone from the stand (0: never goes)
OPTIONAL = {"k_light": 0.0, "light_open": 1.0, "warm_lo": 0.0, "warm_hi": 0.0, "spread_m": 0.0, "leave_live": 0.0}


def load(name: str = "ground4"):
    """(kind names, {trait: array (K,) or (K, 12)}, raw records)."""
    doc = yaml.safe_load((DATA / f"{name}.yaml").read_text())
    raw = (load(doc["base"])[2] if "base" in doc else {}) | doc["kinds"]
    names = list(raw)
    arr = {k: np.array([float(raw[n].get(k, {"value": OPTIONAL.get(k)})["value"]) for n in names]) for k in SCALAR}
    arr |= {k: np.array([[float(v) for v in raw[n][k]["value"]] for n in names]) for k in MONTHLY}
    return names, arr, raw


def init(lead, C, K, fields=FIELDS):
    z = jnp.zeros(tuple(lead) + (C, K))
    return {"gl_live": z, "gl_dead": z, "gl_age": z, "gl_ref": z, "gl_ref_age": z, "gl_here": z,
            "gl_month": jnp.zeros(z.shape + (12, len(fields))), "gl_floor": jnp.ones(tuple(lead) + (C,)),
            "gl_est": jnp.ones(tuple(lead) + (C,))}


def site_factor(moisture, wetness, base_status, p):
    """Water, wetness and soil factors of each kind, (..., C, K); moisture, wetness, base_status (..., C, 1). The trees'
    forms (rates.degree_day_drought, degree_day_soil_water) with the kind's traits; wet_need > 0 asks for wet ground."""
    f_w = jnp.sqrt(jnp.clip(1 - (1 - moisture) / (1 - p["alpha_min"]), 0, 1))
    f_wet = jnp.clip(1 - wetness * (1 - p["wl_tol"]), 0, 1)
    f_wet = f_wet * jnp.where(p["wet_need"] > 0, jnp.clip(wetness / jnp.maximum(p["wet_need"], 1e-9), 0, 1), 1.0)
    r_site = 2.0 + 6.0 * base_status
    f_s = 1 - rates.BASE_WEIGHT * (1 - jnp.exp(-0.5 * ((r_site - p["ellenberg_r"]) / rates.BASE_SD) ** 2))
    return f_w * f_wet * f_s


def warmth(gdd5, p):
    """Warmth factor of each kind, (..., C, K), from the year's degree-days above 5 C, gdd5 (..., C, 1)."""
    span = jnp.maximum(p["warm_hi"] - p["warm_lo"], 1e-9)
    return jnp.where(p["warm_hi"] > 0, jnp.clip((gdd5 - p["warm_lo"]) / span, 0, 1), 1.0)


def _caught(lai, p):
    return 1 - jnp.exp(-K_A * jnp.maximum(lai, p["stubble"]))


def _stage(age, p):
    return jnp.clip(3 * age / jnp.maximum(p["life"], 1e-9), 1, 3)


def _older(age, stock, grew, warm):
    new = jnp.minimum(1.0, grew / jnp.maximum(stock, 1e-9))
    return (age + warm) * (1 - new) + 0.5 * warm * new


def arrive(gs, p, u=None, cell_m=None):
    """Kinds present after this year's arrivals: u (..., C, K) uniforms (a kind absent arrives with chance arrive, or
    spread_m / cell_m where spread_m > 0); kinds whose live mass is under leave_live go first; none: all present."""
    if u is None:
        return jnp.ones_like(gs["gl_live"])
    here = gs["gl_here"] * jnp.where(p["leave_live"] > 0, gs["gl_live"] >= p["leave_live"], True)
    chance = p["arrive"] if cell_m is None else jnp.where(p["spread_m"] > 0, p["spread_m"] / cell_m, p["arrive"])
    return jnp.maximum(here, (u < chance).astype(gs["gl_live"].dtype))


def month(gs, m, tas_m, floor, site, on, p, fields=FIELDS, much=1.0):
    """Month m (0 = January) under air temperature tas_m (..., C|1), C. Arguments as year(); gs["gl_here"] holds this
    year's arrivals. much: a factor on the month's growth, grazed and ungrazed alike. Returns (state, row (..., C, K, len(fields)), the month's establishment term (..., C))."""
    live, dead, age, ref, ref_age, here = (gs[k] for k in ("gl_live", "gl_dead", "gl_age", "gl_ref", "gl_ref_age", "gl_here"))
    # [j, k]: j shades k. Taller kinds shade fully; kinds of the same height share light by leaf area
    K = live.shape[-1]
    taller = (p["tier"][:, None] > p["tier"][None, :]).astype(live.dtype)
    same = ((p["tier"][:, None] == p["tier"][None, :]) & ~jnp.eye(K, dtype=bool)).astype(live.dtype)
    above = taller + 0.5 * same
    pot = p["g"] * site * on[..., None] * here * much
    warm = jnp.maximum(tas_m, 0.0)[..., None] * jnp.asarray(MONTH_DAYS)[m]
    grow, loss = (jnp.asarray(p[k])[:, m] for k in ("grow", "loss"))

    def grown(stock):
        lai = p["sla"] * stock / 1e4
        light = floor[..., None] * jnp.exp(-K_COVER * lai @ above)
        full = rates.light_response_94(jnp.ones_like(light), p["kla"])  # g is the yearly growth measured in full light
        x = jnp.minimum(light / p["light_open"], 1.0)
        sat = x * (1 + p["k_light"]) / (x + jnp.maximum(p["k_light"], 1e-9))
        return lai, pot * grow * jnp.where(p["k_light"] > 0, sat, rates.light_response_94(light, p["kla"]) / full)

    lai_r, g_r = grown(ref)
    lai, g = grown(live)
    g = g * jnp.minimum(1.0, _caught(lai, p) / _caught(lai_r, p))
    age = _older(age, live + g, g, warm)
    ref_age = _older(ref_age, ref + g_r, g_r, warm)
    young = jnp.where(p["life"] > 0, _stage(age, p) / _stage(ref_age, p), 1.0)
    rate = jnp.minimum(loss * young, 0.95)
    to_dead = (live + g) * rate
    live = live + g - to_dead
    ref = (ref + g_r) * (1 - loss)
    decayed = dead * jnp.asarray(p["decay"])[:, m]
    dead = dead + to_dead - decayed
    lai = p["sla"] * live / 1e4
    cover = 1 - jnp.exp(-K_COVER * lai)
    height = (live + dead) / 1e4 / (p["bulk_density"] * jnp.maximum(cover, COVER_MIN))
    fresh = jnp.where(p["life"] > 0, p["fresh"] * (jnp.minimum(ref_age, p["life"]) - jnp.minimum(age, p["life"]))
                      / jnp.maximum(p["life"], 1e-9), 0.0)
    dig_l = jnp.clip(jnp.asarray(p["digest_live"])[:, m] + fresh, 0.0, 0.85) * jnp.ones_like(live)
    dig_d = jnp.asarray(p["digest_dead"])[:, m] * jnp.ones_like(live)
    row = dict(zip(FIELDS, (live, dead, g, to_dead, decayed, lai, cover, height, dig_l, dig_d, age)))
    out = gs | {"gl_live": live, "gl_dead": dead, "gl_age": age, "gl_ref": ref, "gl_ref_age": ref_age}
    return out, jnp.stack([row[k] for k in fields], -1), jnp.prod(1 - p["est_block"] * cover, -1) / 12


def year(gs, tas, floor, site, on, p, u=None, fields=FIELDS, cell_m=None):
    """Twelve months. gs: the gl_* state; tas (..., C|1, 12) air temperature, C; floor (..., C) tree floor light;
    site (..., C, K) from site_factor; on (..., C) 1 where the stand holds plants; u (..., C, K) uniforms for this
    year's arrivals (a kind absent from a stand arrives with chance arrive; none: all present). Returns (state,
    establishment factor (..., C): the year's mean of prod_k (1 - est_block_k cover_k))."""
    gs = gs | {"gl_here": arrive(gs, p, u, cell_m)}
    rows, est = [], 0.0
    for m in range(12):
        gs, row, e = month(gs, m, tas[..., m], floor, site, on, p, fields)
        rows.append(row)
        est = est + e
    return gs | {"gl_month": jnp.stack(rows, -2), "gl_floor": floor}, est


def burn(gs, share, p):
    """A burned share (..., C) of each stand: the kind's share of live and of dead consumed."""
    s = share[..., None]
    return gs | {"gl_live": gs["gl_live"] * (1 - s * p["burn_live"]), "gl_dead": gs["gl_dead"] * (1 - s * p["burn_dead"])}


def set_closing(gs, live, dead, frac):
    """Closing live and dead per cell and kind (..., K), kg DM/ha of cell, shared among a cell's stands by what each
    held; frac (..., C)."""
    out = dict(gs)
    for key, target in (("gl_live", live), ("gl_dead", dead)):
        x = gs[key]
        held = (x * frac[..., None]).sum(-2, keepdims=True)
        scale = jnp.where(held > 0, target[..., None, :] / jnp.maximum(held, 1e-30), 1.0)
        out[key] = x * scale
    return out
