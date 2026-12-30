"""Building #11. Test wet_days="direct_or_flood" (fixing score_or_flood's alder peat bug while
reconciling saturation and flood limits) and wet_years (multi-year persistence before adult
wet/flood mortality) across steady banks, grown-wood shocks, rank-matched independent vs
multi-year-spell flood regimes, single trees (individuals) and the 1% riparian strip bench.

uv run python experiments/flood_wet_persist.py <out_dir> [--small]
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flood_adults import RaisedWater
from flood_floor import Banks

from weald.bench.agreement import RIPARIAN, UPLAND, founders
from weald.bench.common import runner
from weald.ground.contract import Grid
from weald.ground.synthetic import SyntheticGround
from weald.processes.rates import WET_SEASON
from weald.taxa.library import load

# FNR (2021) Table 1 (p. 11) floodplain flood-day regimes: (label, mean d/yr, target 30-yr max d/yr).
REGIMES = (
    ("upper_hw", 4.5, 30.0),
    ("mid_hw", 9.0, 47.0),
    ("lower_hw", 20.0, 72.0),
    ("softwood", 100.0, 195.0),
)


class SpatioTemporalBanks(Banks):
    """Banks with per-year flood_days (years, nx) and per-year, per-row, per-col water_depth (years, ny, nx, 12)."""

    def forcing(self, years):
        f = super().forcing(years)
        ys = np.asarray(list(years), int)
        fd = self.series[ys][:, None, :, None]
        f["flood_days"] = np.broadcast_to(fd, f["site_fraction"].shape)
        f["water_depth"] = self.depth_series[ys][..., None, :]
        return f


def make_rank_matched_regimes(n_years: int, history_seeds=(101, 202, 303), rho: float = 0.65):
    """For each FNR Table 1 regime and history seed, generate an independent Gamma series (exact mean,
    approximately tuned 30-yr quantile) and an AR(1) rank-reordered wet-spell series with the EXACT
    same 100 annual values (identical marginal mean, variance, quantiles and peak)."""
    meta = []
    cols = []
    for reg_i, (name, mean, max30) in enumerate(REGIMES):
        # Calibrate Gamma shape k deterministically on a fixed pilot draw so k depends only on regime.
        cal_rng = np.random.default_rng(2026)
        best_k, best_err = 1.0, np.inf
        for k in np.geomspace(0.15, 20.0, 400):
            s = cal_rng.gamma(k, mean / k, size=5000)
            err = abs(np.quantile(s, 29 / 30) - max30)
            if err < best_err:
                best_k, best_err = k, err
        for hseed in history_seeds:
            rng = np.random.default_rng(hseed * 31 + reg_i)
            raw = np.minimum(rng.gamma(best_k, mean / best_k, size=n_years), 365.0)
            raw = np.clip(raw * (mean / raw.mean()), 0.0, 365.0)
            # Independent ordering
            meta.append((name, "indep", hseed))
            cols.append(raw)
            # AR(1) Gaussian latent process -> rank-match the exact same sorted values for wet spells
            z = np.empty(n_years, float)
            z[0] = rng.standard_normal()
            sd = np.sqrt(1.0 - rho * rho)
            for t in range(1, n_years):
                z[t] = rho * z[t - 1] + sd * rng.standard_normal()
            order = np.argsort(np.argsort(z))
            spells = np.sort(raw)[order]
            np.testing.assert_array_equal(np.sort(spells), np.sort(raw))
            meta.append((name, "spells", hseed))
            cols.append(spells)
    return meta, np.stack(cols, axis=1)


def run_steady(out: Path, small: bool, lib):
    months = [0, 1, 3, 6] if small else [0, 1, 2, 3, 4, 5, 6]
    days = [0, 12, 40, 98] if small else [0, 5, 12, 25, 35, 40, 60, 98, 120, 181]
    seeds = [1] if small else [1, 2, 3]
    years = 15 if small else 100
    g = Banks(Grid(len(months), len(days), 100.0), classes=(RIPARIAN,), site_fraction=np.ones(1),
              precip=750.0, class_overrides={"scour": 0.0})
    g.depth = np.full((len(months), 12), 0.5)
    for i, n in enumerate(months):
        g.depth[i, WET_SEASON[0]:WET_SEASON[0] + n] = 0.1
    g.class_overrides["flood_days"] = np.array(days, float)[:, None]
    arms = (
        ("direct_fnr", "direct", "fnr_checked"),
        ("sof_fnr", "score_or_flood", "fnr_checked"),
        ("dof_fnr", "direct_or_flood", "fnr_checked"),
        ("dof_lib", "direct_or_flood", "library"),
        ("dof_willow", "direct_or_flood", "fnr_willow"),
    )
    if small:
        arms = arms[:3]
    with (out / "steady.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "seed", "months", "days", "stems", "ba", *lib.names])
        for name, wd_mode, fl_mode in arms:
            r = runner("bins", g, lib=lib, seed_rain=1.0, disturbance="none",
                       wet_days=wd_mode, flood_limits=fl_mode)
            for seed in seeds:
                _, raw, area = r.run(range(years), seed=seed)
                assert np.all(area == 10000) and np.isfinite(raw).all()
                for i, m in enumerate(months):
                    for j, d in enumerate(days):
                        stems, ba = raw[-1, i, j, 0, :, :2].T
                        shares = ba / ba.sum() if ba.sum() else np.full_like(ba, np.nan)
                        w.writerow([name, seed, m, d, float(stems.sum()), float(ba.sum()), *shares])


def run_shocks(out: Path, small: bool, lib):
    months = [0, 1] if small else [0, 1, 3, 6]
    days = [0, 40, 98] if small else [0, 40, 98, 120, 181]
    seeds = [1] if small else [1, 2, 3]
    start = 15 if small else 100
    g = RaisedWater(Grid(len(months), len(days), 100.0), classes=(RIPARIAN,), site_fraction=np.ones(1),
                    precip=750.0, class_overrides={"scour": 0.0, "flood_days": np.array(days, float)[:, None]})
    g.start = start
    g.depth = np.full((len(months), 12), 0.5)
    for i, n in enumerate(months):
        g.depth[i, WET_SEASON[0]:WET_SEASON[0] + n] = 0.1
    arms = (
        ("dir_y1", "direct", "months", 1),
        ("dir_y2", "direct", "months", 2),
        ("dir_y3", "direct", "months", 3),
        ("dir_sq", "direct", "flood_square", 1),
        ("dof_y1", "direct_or_flood", "months", 1),
        ("dof_y2", "direct_or_flood", "months", 2),
        ("dof_y3", "direct_or_flood", "months", 3),
    )
    if small:
        arms = (arms[0], arms[2], arms[4], arms[6])
    starts = {}
    with (out / "shocks.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "seed", "year", "months", "days", "stems", "ba", *lib.names])
        for name, wd_mode, ramp, wy in arms:
            r = runner("bins", g, lib=lib, seed_rain=1.0, disturbance="none",
                       flood_limits="fnr_checked", wet_days=wd_mode, wet_ramp=ramp, wet_years=wy)
            for seed in seeds:
                _, raw, area = r.run(range(start + 7), seed=seed)
                assert np.all(area == 10000) and np.isfinite(raw).all()
                init = np.asarray(raw[start - 1])
                np.testing.assert_array_equal(starts.setdefault(seed, init), init)
                for year in (0, 1, 2, 3, 5, 7):
                    for i, m in enumerate(months):
                        for j, d in enumerate(days):
                            stems, ba = raw[start + year - 1, i, j, 0, :, :2].T
                            shares = ba / ba.sum() if ba.sum() else np.full_like(ba, np.nan)
                            w.writerow([name, seed, year, m, d, float(stems.sum()), float(ba.sum()), *shares])


def write_regime_stats(out: Path, meta, series):
    # Record series statistics and consecutive exceedance counts (>11 d elm, >37.5 d ash, >97 d oak)
    thresholds = (11.0, 37.5, 97.0)
    counts = [f"{name}_gt{int(thr)}" for thr in thresholds for name in ("n", "run2", "run3")]
    with (out / "regime_stats.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["regime", "corr", "hseed", "mean", "p90", "max", "lag1_r", *counts])
        for j, (reg, corr, hs) in enumerate(meta):
            s = series[:, j]
            lag1 = float(np.corrcoef(s[:-1], s[1:])[0, 1]) if np.std(s) > 0 else 0.0
            stats = []
            for thr in thresholds:
                ex = s > thr
                run = 0
                c2 = c3 = 0
                for v in ex:
                    run = run + 1 if v else 0
                    c2 += int(run >= 2)
                    c3 += int(run >= 3)
                stats.extend([int(ex.sum()), c2, c3])
            w.writerow([reg, corr, hs, float(s.mean()), float(np.quantile(s, 0.9)), float(s.max()), lag1, *stats])


def run_regimes(out: Path, small: bool, lib):
    years = 20 if small else 100
    hseeds = (101,) if small else (101, 202, 303)
    seeds = [1] if small else [1, 2, 3]
    sat_rows = ("0mo", "1mo", "var_sat") if small else ("0mo", "1mo", "2mo", "var_sat")
    meta, series = make_rank_matched_regimes(years, history_seeds=hseeds)
    write_regime_stats(out, meta, series)
    # Build water_depth series (years, ny, nx, 12)
    ny, nx = len(sat_rows), len(meta)
    depth_series = np.full((years, ny, nx, 12), 0.5)
    a = WET_SEASON[0]
    for i, label in enumerate(sat_rows):
        if label.endswith("mo"):
            n_mo = int(label[:-2])
            if n_mo > 0:
                depth_series[:, i, :, a : a + n_mo] = 0.1
        else:  # var_sat: 0, 1 or 2 saturated months per year following annual flood terciles
            for j in range(nx):
                s = series[:, j]
                q1, q2 = np.quantile(s, [1 / 3, 2 / 3])
                for t in range(years):
                    n_mo = 2 if s[t] > q2 else (1 if s[t] > q1 else 0)
                    if n_mo > 0:
                        depth_series[t, i, j, a : a + n_mo] = 0.1
    arms = (
        ("dir_y1", "direct", 1),
        ("dir_y2", "direct", 2),
        ("dir_y3", "direct", 3),
        ("dof_y1", "direct_or_flood", 1),
        ("dof_y2", "direct_or_flood", 2),
        ("dof_y3", "direct_or_flood", 3),
    )
    if small:
        arms = (arms[0], arms[2], arms[3], arms[5])
    with (out / "regimes.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "seed", "sat_row", "regime", "corr", "hseed", "stems", "ba", *lib.names])
        # Replay each ordering on the same grid so the demographic draws use the same cell IDs.
        pairs = [(reg, hs) for reg, corr, hs in meta if corr == "indep"]
        for corr in ("indep", "spells"):
            columns = [meta.index((reg, corr, hs)) for reg, hs in pairs]
            g = SpatioTemporalBanks(Grid(ny, len(columns), 100.0), classes=(RIPARIAN,), site_fraction=np.ones(1),
                                    precip=750.0, class_overrides={"scour": 0.0})
            g.depth = np.full((ny, 12), 0.5)
            g.series = series[:, columns]
            g.depth_series = depth_series[:, :, columns]
            for name, wd_mode, wy in arms:
                r = runner("bins", g, lib=lib, seed_rain=1.0, disturbance="none",
                           flood_limits="fnr_checked", wet_days=wd_mode, wet_years=wy)
                for seed in seeds:
                    _, raw, area = r.run(range(years), seed=seed)
                    assert np.all(area == 10000) and np.isfinite(raw).all()
                    for i, srow in enumerate(sat_rows):
                        for j, (reg, hs) in enumerate(pairs):
                            stems, ba = raw[-1, i, j, 0, :, :2].T
                            shares = ba / ba.sum() if ba.sum() else np.full_like(ba, np.nan)
                            w.writerow([name, seed, srow, reg, corr, hs, float(stems.sum()), float(ba.sum()), *shares])


def run_individuals_check(out: Path, small: bool, lib):
    """Cross-check wet_years=1 vs 3 on single trees (individuals, 1/12 ha patch) over a grown-wood shock."""
    months = [0] if small else [0, 1]
    days = [0, 98] if small else [0, 40, 98, 120]
    seeds = [1] if small else [1, 2, 3]
    start = 15 if small else 80
    patch_m2 = 833.0
    g = RaisedWater(Grid(len(months), len(days), 100.0), classes=(RIPARIAN,), site_fraction=np.ones(1),
                    precip=750.0, class_overrides={"scour": 0.0, "flood_days": np.array(days, float)[:, None]})
    g.start = start
    g.depth = np.full((len(months), 12), 0.5)
    for i, n in enumerate(months):
        g.depth[i, WET_SEASON[0]:WET_SEASON[0] + n] = 0.1
    starts = {}
    with (out / "individuals_shock.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "seed", "year", "months", "days", "stems", "ba", *lib.names])
        for name, wd_mode, wy in (("dof_y1", "direct_or_flood", 1), ("dof_y3", "direct_or_flood", 3)):
            r = runner("individuals", g, lib=lib, seed_rain=1.0, disturbance="none",
                       patch_m2=patch_m2, slots=1024,
                       flood_limits="fnr_checked", wet_days=wd_mode, wet_years=wy)
            for seed in seeds:
                _, raw, area = r.run(range(start + 7), seed=seed)
                assert np.all(area == 10000) and np.isfinite(raw).all()
                assert not r.slot_cap_hit, f"individuals slot cap hit in {name}, seed {seed}"
                init = np.asarray(raw[start - 1])
                np.testing.assert_array_equal(starts.setdefault(seed, init), init)
                for year in (0, 1, 2, 3, 7):
                    for i, m in enumerate(months):
                        for j, d in enumerate(days):
                            stems, ba = raw[start + year - 1, i, j, 0, :, :2].T
                            shares = ba / ba.sum() if ba.sum() else np.full_like(ba, np.nan)
                            w.writerow([name, seed, year, m, d, float(stems.sum()), float(ba.sum()), *shares])


class _StripDepth:
    """Wrap SyntheticGround to assign a chosen number of growing-season saturated months to the riparian class only."""

    def __init__(self, g, rip_months: int):
        self.g, self.rip_months = g, rip_months

    def __getattr__(self, k):
        return getattr(self.g, k)

    def forcing(self, years):
        f = self.g.forcing(years)
        sf = np.asarray(f["site_fraction"])
        wd = np.full(sf.shape + (12,), 0.5)
        if self.rip_months > 0:
            a = WET_SEASON[0]
            wd[..., 1, a : a + self.rip_months] = 0.1
        return f | {"water_depth": wd}


def run_rare_class(out: Path, small: bool, lib):
    """Built-in agreement.rare_class bench with 0, 1 and 2 saturated months on the 1% riparian strip (annual scour 0.03)."""
    n, seeds, years = (4, [1], 30) if small else (8, [1, 2, 3], 300)
    rip_months_list = (1,) if small else (0, 1, 2)
    spec = lib.names.index("white_willow")
    with (out / "rare_class.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "rip_months", "strip", "seed", "ww_persist", "taxa_per_cell", "rip_stems_ha", "rip_ba_m2ha", *lib.names])
        for arm in ("direct", "direct_or_flood"):
            for rm in rip_months_list:
                for strip in (0.0, 0.01):
                    base_g = SyntheticGround(Grid(n, n, 100.0), t_mean=9.0, precip=750.0,
                                             classes=(UPLAND, RIPARIAN), site_fraction=np.array([1.0 - strip, strip]))
                    g = _StripDepth(base_g, rm)
                    run = runner("bins", g, lib=lib, dispersal="two_dt", edges="wrapped", support_m=300.0,
                                 flood_limits="fnr_checked", wet_days=arm)
                    st0 = founders(run, run.init_state())
                    fn = jax.jit(jax.vmap(run._scan_impl, in_axes=(0, None, None, None, 0, None)))
                    state = jax.tree.map(lambda x: jnp.broadcast_to(x, (len(seeds),) + x.shape), st0)
                    for start in range(0, years, run.chunk):
                        yrs = range(start, min(start + run.chunk, years))
                        state, (raw, _) = fn(state, run.forcing(yrs), jnp.arange(yrs.start, yrs.stop), run.params,
                                             jnp.asarray(seeds, jnp.uint32), run.gcell)
                    stems = np.asarray(state["n"]).sum(-1)
                    alive = stems.sum(-2) > 0
                    raw_last = np.asarray(raw)[:, -1]
                    for k, seed in enumerate(seeds):
                        ww = float(alive[k, ..., spec].mean())
                        taxa = float(alive[k].sum(-1).mean())
                        if strip > 0:
                            rip_area_ha = n * n * strip
                            rip_stems = float(raw_last[k, ..., 1, :, 0].sum() / rip_area_ha)
                            rip_ba_t = raw_last[k, ..., 1, :, 1].sum((0, 1))
                            rip_ba = float(rip_ba_t.sum() / rip_area_ha)
                            shares = rip_ba_t / rip_ba_t.sum() if rip_ba_t.sum() > 0 else np.full(len(lib.names), np.nan)
                        else:
                            rip_stems, rip_ba = 0.0, 0.0
                            shares = np.full(len(lib.names), np.nan)
                        w.writerow([arm, rm, strip, seed, ww, taxa, rip_stems, rip_ba, *shares])


def main():
    small = "--small" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--small"]
    if not args:
        sys.exit("usage: uv run python experiments/flood_wet_persist.py <out_dir> [--small]")
    out = Path(args[0])
    out.mkdir(parents=True, exist_ok=True)
    lib = load("british15+riparian")
    t0 = time.time()
    for label, fn in (("steady", run_steady), ("shocks", run_shocks), ("regimes", run_regimes),
                      ("individuals", run_individuals_check), ("rare_class", run_rare_class)):
        t1 = time.time()
        fn(out, small, lib)
        print(f"{label}: {time.time() - t1:.1f}s", flush=True)
    print(f"total: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
