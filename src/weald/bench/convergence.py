"""Convergence: numerical results approaching a limit or an analytic answer."""

from __future__ import annotations

import jax.numpy as jnp
from itertools import product

import numpy as np

from ..core.model import RAW
from ..core.spatial import disperse, kernels
from ..ground.synthetic import SyntheticGround
from ..processes import rates
from ..core.model import Config
from .common import Collector, Result, preset, runner, taxa, timer

NEUTRAL = ["gdd", "drought", "wet", "cold", "soil", "flood", "base"]
H = RAW.index("nh")
S = RAW.index("stems")


def _lone_cohort(rep, taxon="oak", years=80, **cfg):
    """One cohort of 10 stems at H0 on a 1 km2 stand: no shading, neutral climate, no mortality,
    no recruitment. Returns the stems-weighted mean height by year and its reference; under diameter growth the
    mean dbh and the (D, H) increment solved finely in time at the cohort's R."""
    g = SyntheticGround.sites([{}], patches=1, cell_m=1000.0)
    lib = taxa([taxon])
    run = runner(rep, g, lib=lib, rec_kw={"off": NEUTRAL}, mortality=(), disturbance_interval=None,
                 est_cap=0.0, number="expected" if rep == "bins" else "whole", observe="domain", **cfg)
    m = run.model
    diam = m.cfg.growth_state == "diameter"
    st = run.init_state()
    if rep == "bins":
        st = st | {"n": st["n"].at[0, 0, 1, 0, 0].set(10.0)}
        if diam:
            st = st | {"h": st["h"].at[0, 0, 1, 0, 0].set(rates.H0)}
    else:
        st = st | {"n": st["n"].at[0, 0, 1, :10].set(1.0), "h": st["h"].at[0, 0, 1, :10].set(rates.H0)}
        if diam:
            st = st | {"d0": st["d0"].at[0, 0, 1, :10].set(m._d0_rec)}
    if not diam:
        # The year-0 step grows the cohort once; heights are read at the end of each year.
        _, raw, _ = run.run(range(years), state=st)
        mean_h = raw[:, 0, H] / raw[:, 0, S]
        p = run.params
        t = np.arange(1, years + 1)
        exact = rates.logistic_height(t, float(p["h_max"][0]), float(p["r"][0]))
        return mean_h, exact, run
    p = m.live(run.params)
    f = {k: v[0] for k, v in run.forcing(range(1)).items()}
    out = m._rates(st, f, p)
    n0 = np.asarray(out[2])
    R = float(np.asarray(out[-1])[n0 > 0].ravel()[0])
    pe = {k: np.asarray(v).ravel()[0] for k, v in p.items()}
    g_s, kg = m._slope(pe, 1.0)
    ds = []
    for y in range(years):
        st, _, _ = run.run(range(y, y + 1), state=st)
        h, n, q, _ = m._elements(st, p)
        d = np.asarray(rates.stem_dbh(h, q)); n = np.asarray(n)
        ds.append(float((d * n).sum() / n.sum()))
    return np.array(ds), _dh_solve(float(pe["h_max"]), float(g_s), float(kg), R, years), run


def _dh_solve(h_max, g_s, kg, R, years, steps=1000):
    """Mean dbh by year from (D_REC, H0) under dD/dt = ForClim's increment x R, dH = f_h dD, solved at dt 1/steps."""
    d, h, out = rates.D_REC, rates.H0, []
    for _ in range(years):
        for _ in range(steps):
            fh = g_s * (1 - (h - rates.H0) / (h_max - rates.H0))
            dd = max(kg * d * (1 - h / h_max) / (200 * h + 100 * fh * d), 0.0) * R / steps
            d, h = d + dd, min(h + fh * dd, h_max)
        out.append(d)
    return np.array(out)


def bins_limit(col: Collector, quick=False):
    Ks = [10, 20, 40, 80, 160] if not quick else [10, 40, 160]
    errs = []
    with timer() as t:
        for K in Ks:
            m, exact, run = _lone_cohort("bins", n_bins=K)
            errs.append(float(np.abs(m - exact).max()))
    order = np.polyfit(np.log(Ks), np.log(errs), 1)[0]
    mono = all(b < a for a, b in zip(errs, errs[1:]))
    unit = "max |mean dbh - fine solution| cm" if run.model.cfg.growth_state == "diameter" else "max |mean h - closed form| m"
    for K, e in zip(Ks, errs):
        col.add(Result("convergence", "height_bins_limit", f"K={K}", unit, e,
                       note="bins, expected stems, oak, neutral climate"))
    col.add(Result("convergence", "height_bins_limit", "trend", "observed order in K", float(-order), 1.0, 0.5,
                   bool(mono and -order > 0.5), runtime_s=t["s"],
                   note="upwind advection is first order; errors " + ", ".join(f"{e:.3g}" for e in errs)))


def individual_growth(col: Collector, quick=False):
    if preset("individuals").get("growth_state", Config.growth_state) == "diameter":
        return _individual_diameter(col)
    subs = [1, 2, 4, 8, 16] if not quick else [1, 4, 16]
    errs = []
    with timer() as t:
        for s in subs:
            m, exact, _ = _lone_cohort("individuals", substeps=s)
            errs.append(float(np.abs(m - exact).max()))
    order = np.polyfit(np.log(subs), np.log(errs), 1)[0]
    for s, e in zip(subs, errs):
        col.add(Result("convergence", "growth_closed_form", f"substeps={s}", "max |h - closed form| m", e,
                       note="individuals, Euler"))
    col.add(Result("convergence", "growth_closed_form", "trend", "observed order in dt", float(-order), 1.0, 0.2,
                   abs(-order - 1.0) <= 0.2, runtime_s=t["s"], note="Euler is first order"))


def _individual_diameter(col: Collector):
    """Diameter growth takes one step a year, so there is no order in dt to observe: the cohort against the fine
    solution of the same increment, which is the yearly step's own error."""
    with timer() as t:
        m, fine, _ = _lone_cohort("individuals")
    e_fine = float(np.abs(m - fine).max())
    col.add(Result("convergence", "growth_closed_form", "yearly step", "max |dbh - fine solution| cm", e_fine,
                   note="individuals, diameter growth; Euler at dt = 1 yr"))
    col.add(Result("convergence", "growth_closed_form", "trend", "relative error at dt = 1 yr", e_fine / float(np.abs(fine).max()),
                   0.0, 0.05, e_fine / float(np.abs(fine).max()) <= 0.05, runtime_s=t["s"],
                   note="one step a year, no substeps; a first-order step on a smooth increment"))


def self_thinning(col: Collector, quick=False):
    """Even-aged stand planted dense; slope of log N on log Dq while stress mortality thins it."""
    out = {}
    with timer() as t:
        reps = ("bins",) if quick else ("bins", "individuals")
        for rep, rule, taxon in product(reps, ("slow_growth_forclim", "slow_growth_stress"), ("beech", "birch")):
            g = SyntheticGround.sites([{}], patches=1 if rep == "bins" else 16, cell_m=30.0)
            lib = taxa([taxon])
            kw = dict(n_bins=120) if rep == "bins" else dict(slots=600)
            run = runner(rep, g, lib=lib, rec_kw={"off": NEUTRAL}, disturbance_interval=None,
                         est_cap=0.0, number="expected" if rep == "bins" else "whole", observe="domain",
                         mortality=(rule,), **kw)
            st = run.init_state()
            n0 = 500  # stems on 900 m2, about 5500 /ha
            if rep == "bins":
                st = st | {"n": st["n"].at[..., 1, 0, 0].set(float(n0))}
            else:
                st = st | {"n": st["n"].at[..., 1, :n0].set(1.0), "h": st["h"].at[..., 1, :n0].set(rates.H0)}
            _, raw, area = run.run(range(300), state=st)
            N = raw[:, 0, S] / area * 1e4
            ba = raw[:, 0, RAW.index("ba")] / area * 1e4
            dq = 200 * np.sqrt(ba / np.pi / np.maximum(N, 1e-9))
            dN = -np.diff(np.log(np.maximum(N, 1e-9)), prepend=np.log(max(N[0], 1e-9)))
            thin = (dN > 0.005) & (N > 50) & (N < 0.9 * N[0])
            if thin.sum() < 5:
                out[(rep, rule, taxon)] = (np.nan, int(thin.sum()))
                continue
            slope = np.polyfit(np.log(dq[thin]), np.log(N[thin]), 1)[0]
            out[(rep, rule, taxon)] = (float(slope), int(thin.sum()))
    for (rep, rule, taxon), (slope, npts) in out.items():
        ok = bool(np.isfinite(slope) and abs(slope - (-1.605)) <= 0.5)
        col.add(Result("convergence", "self_thinning_slope", f"{rep} {rule} {taxon}", "d log N / d log Dq", slope, -1.605, 0.5,
                       ok, n=npts, runtime_s=t["s"] / len(out),
                       note="Reineke 1933 reference; crown area ~ dbh^1.5 sets the model's own limit near -1.5"))


def _ide_speed(K2, cell_m, R0=2.0, L=1200, years=120):
    """Integrodifference spread on a strip one cell wide, wrapped across it, with Beverton-Holt
    growth; the strip's kernel is the 2-D kernel's marginal. Returns (measured, analytic) m/yr."""
    k1 = K2.sum(0)  # marginal along x (offsets in y fold onto the strip)
    R = (k1.size - 1) // 2
    j = np.arange(-R, R + 1)
    ss = np.linspace(1e-3, 5, 20000)
    c = np.log(R0 * (k1[None, :] * np.exp(ss[:, None] * j[None, :])).sum(1)) / ss
    analytic = float(c.min()) * cell_m
    N = np.zeros((1, L, 1))
    N[0, :10, 0] = 1.0
    N = jnp.asarray(N)
    K = jnp.asarray(K2[None])
    fronts = []
    for _ in range(years):
        grown = R0 * N / (1 + (R0 - 1) * N)
        N = disperse(grown, np.asarray(K), "wrapped_y")
        fronts.append(float((np.asarray(N)[0, :, 0] > 0.5).sum()))
    f = np.array(fronts)
    measured = float(np.polyfit(np.arange(years // 2, years), f[years // 2 :], 1)[0]) * cell_m
    return measured, analytic, f


def spread(col: Collector, quick=False):
    cell = 10.0
    with timer() as t:
        for kind, a in (("exponential", 15.0), ("gaussian", 20.0)):
            K, _ = kernels(kind, [a], cell, support_m=110.0)
            m, an, _ = _ide_speed(K[0], cell)
            err = abs(m - an) / an
            col.add(Result("convergence", "spread_speed", f"{kind} a={a:g} m", "front speed m/yr", m, an, 0.03,
                           err <= 0.03, note=f"relative error {err:.3%}; Kot et al. 1996 minimum-speed formula on the discrete kernel"))
        K, _ = kernels("two_dt", [30.0], cell, support_m=110.0)
        _, _, f = _ide_speed(K[0], cell)
        inc = np.diff(f) * cell
        col.add(Result("convergence", "spread_speed", "two_dt u=30 m (truncated at 110 m)", "front speed m/yr",
                       float(inc[-30:].mean()), None, None, None, runtime_s=t["s"],
                       note="2Dt has no analytic speed without truncation (fat tail); truncated kernel travels at a constant speed"))


SUITE = (bins_limit, individual_growth, self_thinning, spread)


def run_all(col: Collector, quick=False):
    for f in SUITE:
        try:
            f(col, quick)
        except Exception as e:
            col.add(Result("convergence", f.__name__, "-", "-", None, status="failed", note=repr(e)[:300]))
