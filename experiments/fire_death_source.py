"""Building #110. fire_death read at source: Ryan & Reinhardt (1988) and Thonicke et al.
(2010, SPITFIRE) against weald's borrowed numbers, and how the death chance of a mid-size
oak and pine moves across every declared range.

Run before any change, this is the forecast (the arm exact_1988 is the inch version converted,
not the paper's printed Table 4: see correction in the yaml): the inch/percent -> cm/fraction
conversion of the 1988 equation moves P by at most 0.008; the authors' own Ryan & Amman
(1994) revision moves a mid oak/pine by about +0.03; bark thickness is the big lever
(x0.5 / x2 bark: about +0.25 / -0.23 at low intensity). Arms are computed with the live
module (rates.RR / rates.CROWN_FRAC swapped per arm, restored after) plus one planted
stand per kind burnt through Model.burn, so stems and trunk area killed are counted,
not only P.

uv run python experiments/fire_death_source.py <out_dir>
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.taxa.library import load

LIB = load("british15")
RR_ILAND = (-1.466, 1.91, -0.1775, -5.41)  # Ryan & Reinhardt 1988 Table 4 as printed, and as iLand gives it (weald)
# Reinhardt & Ryan 1988, Fire Mgmt Notes 49(4) p. 31: Pm = 1/(1+exp(-(1.466 - 4.862 B
# + 1.156 B^2 + 0.000535 C^2))), B inches, C % crown volume scorched. Converted; not the printed Table 4:
RR_EXACT = (-1.466, 4.862 / 2.54, -1.156 / 2.54**2, -0.000535 * 100**2)
# Thonicke et al. 2010 Table 1 neighbouring PFT rows: (F, bark par1, par2)
TNE = (0.1, 0.0367, 0.0592)  # temperate needleleaved evergreen (pine's alternative row)
TBE = (0.371, 0.0451, 0.1412)  # temperate broadleaved evergreen (bound only for oak)
KWS = (200.0, 500.0, 2000.0, 5000.0)


def p_of(kind, **over):
    t = LIB.taxa[kind]
    p = {k: float(t[k]["value"]) for k in ("fire_f", "bark_slope", "bark_0", "h_max")}
    p.update(over)
    return {k: jnp.asarray(v) for k, v in p.items()}


def h_at_dbh(kind, target=35.0):
    p = p_of(kind)
    hs = np.linspace(1.4, 0.95 * float(p["h_max"]), 4001)
    ds = np.asarray(rates.stem_dbh(jnp.asarray(hs), p))
    return float(hs[int(np.argmin(np.abs(ds - target)))])


def ra1994(h, p, kw, crown_frac):
    """Ryan & Amman (1994) eq. 1: BT cm, crown scorched as a fraction."""
    crown = crown_frac * h
    s = min(max((float(p["fire_f"]) * kw**0.667 - h + crown) / crown, 0.0), 1.0)
    bt = float(p["bark_slope"]) * float(rates.stem_dbh(jnp.asarray(h), p)) + float(p["bark_0"])
    return 1.0 / (1.0 + math.exp(-1.941 + 6.316 * (1 - math.exp(-0.3937 * bt)) - 5.35 * s * s))


def arm_p(kind, h, kw, arm):
    was_rr, was_cf = rates.RR, rates.CROWN_FRAC
    try:
        if arm == "base_iland":
            rates.RR = RR_ILAND
            return float(rates.fire_death(jnp.asarray(h), p_of(kind), kw))
        if arm == "exact_1988":
            rates.RR = RR_EXACT
            return float(rates.fire_death(jnp.asarray(h), p_of(kind), kw))
        if arm == "ryan_amman_1994":
            return ra1994(h, p_of(kind), kw, rates.CROWN_FRAC)
        if arm == "crown_0.25":
            rates.CROWN_FRAC = 0.25
            return float(rates.fire_death(jnp.asarray(h), p_of(kind), kw))
        if arm == "crown_0.50":
            rates.CROWN_FRAC = 0.50
            return float(rates.fire_death(jnp.asarray(h), p_of(kind), kw))
        if arm == "bark_x0.5":
            t = LIB.taxa[kind]
            return float(rates.fire_death(jnp.asarray(h), p_of(kind, bark_slope=0.5 * float(t["bark_slope"]["value"]), bark_0=0.5 * float(t["bark_0"]["value"])), kw))
        if arm == "bark_x2":
            t = LIB.taxa[kind]
            return float(rates.fire_death(jnp.asarray(h), p_of(kind, bark_slope=2 * float(t["bark_slope"]["value"]), bark_0=2 * float(t["bark_0"]["value"])), kw))
        if arm == "alt_pft_row":
            f, s, b = TNE if kind == "pine" else TBE
            return float(rates.fire_death(jnp.asarray(h), p_of(kind, fire_f=f, bark_slope=s, bark_0=b), kw))
        raise KeyError(arm)
    finally:
        rates.RR, rates.CROWN_FRAC = was_rr, was_cf


ARMS = ("base_iland", "exact_1988", "ryan_amman_1994", "crown_0.25", "crown_0.50", "bark_x0.5", "bark_x2", "alt_pft_row")


def main(out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for kind in ("oak", "pine"):
        for label, h in (("mid_dbh35", h_at_dbh(kind)), ("small_8m", 8.0)):
            for kw in KWS:
                row = {"kind": kind, "tree": label, "h_m": round(h, 2), "kw": kw}
                for arm in ARMS:
                    row[arm] = round(arm_p(kind, h, kw, arm), 4)
                rows.append(row)
                print(row)
    with open(out / "fire_death_arms.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # Planted stands burnt whole (expected stems): stems and trunk area killed per kind.
    # Deaths come from Model.burn and trunk area from the same represented elements
    # (_elements: bin-centre diameters), so both counts describe the same stems at the
    # same diameters. rates.RR / CROWN_FRAC are set for the whole arm, burn included,
    # and the bark arms ride the same plumbing through run.params.
    srows = []
    for kind in ("oak", "pine", "beech", "birch"):
        h = h_at_dbh(kind)
        run = runner("bins", SyntheticGround.sites([{}], patches=1), disturbance="fire",
                     number="expected", disturbance_interval=None)
        st = run.init_state(0)
        st, _ = run.plant(st, kind, 200, h)
        m = run.model
        ti = run.lib.names.index(kind)
        for kw in (500.0, 2000.0):
            for arm in ("base_iland", "exact_1988", "bark_x0.5", "bark_x2", "crown_0.50"):
                was_rr, was_cf = rates.RR, rates.CROWN_FRAC
                was_bark = {k: run.params[k] for k in ("bark_slope", "bark_0")}
                try:
                    if arm == "base_iland":
                        rates.RR = RR_ILAND
                    elif arm == "exact_1988":
                        rates.RR = RR_EXACT
                    elif arm == "crown_0.50":
                        rates.CROWN_FRAC = 0.50
                    elif arm in ("bark_x0.5", "bark_x2"):
                        f = 0.5 if arm == "bark_x0.5" else 2.0
                        for k in was_bark:
                            run.params[k] = was_bark[k].at[ti].set(was_bark[k][ti] * f)
                    h_e, n_e, pe, _ = m._elements(st, m.live(run.params))
                    _, killed = run.burn(st, 1.0, kw)
                    gone = n_e * rates.fire_death(h_e, pe, kw)
                    stems = float(np.asarray(killed).sum())
                    assert abs(stems - float(gone.sum())) < 1e-4, (kind, kw, arm, stems, float(gone.sum()))
                    dbh = float((n_e * rates.stem_dbh(h_e, pe)).sum() / n_e.sum())
                    area = float((gone * rates.basal_area(h_e, pe)).sum())
                finally:
                    rates.RR, rates.CROWN_FRAC = was_rr, was_cf
                    run.params.update(was_bark)
                srows.append({"kind": kind, "h_m": round(h, 2), "dbh_cm": round(dbh, 1), "kw": kw,
                              "arm": arm, "stems_killed_of_200": round(stems, 1),
                              "trunk_area_killed_m2": round(area, 3)})
                print(srows[-1])
    with open(out / "fire_death_stands.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(srows[0]))
        w.writeheader()
        w.writerows(srows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "out/fire_death_source")
