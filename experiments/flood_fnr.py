"""Building #11. Primary FNR (2021) flood-limit check across steady banks, grown-wood shocks,
variable FNR Table 1 floodplain regimes and the built-in 1% riparian strip bench.

uv run python experiments/flood_fnr.py <out_dir> [--small]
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


class VariableBanks(Banks):
    """Banks with per-year flood_days (years, nx) supplied per column."""

    def forcing(self, years):
        f = super().forcing(years)
        ys = np.asarray(list(years), int)
        # self.series shape: (n_years, nx) -> broadcast to (len(ys), ny, nx, 1)
        fd = self.series[ys][:, None, :, None]
        f["flood_days"] = np.broadcast_to(fd, f["site_fraction"].shape)
        return f


def make_regime_series(n_years: int, seed: int = 2021) -> tuple[list[str], np.ndarray]:
    """Generate paired steady and gamma-variable annual flood-day series approximately tuned to FNR Table 1 means and 30-yr maxima.
    Returns (column_labels, series[n_years, n_cols])."""
    rng = np.random.default_rng(seed)
    labels, cols = [], []
    # Shape k chosen so a 30-yr Gamma(k, mean/k) draw has ~97th percentile near the FNR Table 1 30-yr max.
    for name, mean, max30 in REGIMES:
        labels.append(f"{name}_steady")
        cols.append(np.full(n_years, mean, float))
        # Solve approximately for gamma shape k where Q_0.967(Gamma(k, mean/k)) ~= max30.
        best_k, best_err = 1.0, np.inf
        for k in np.geomspace(0.15, 20.0, 400):
            s = rng.gamma(k, mean / k, size=5000)
            err = abs(np.quantile(s, 29 / 30) - max30)
            if err < best_err:
                best_k, best_err = k, err
        raw = np.minimum(rng.gamma(best_k, mean / best_k, size=n_years), 365.0)
        # Rescale to match the exact mean so steady vs variable is a pure variance comparison.
        raw = np.clip(raw * (mean / raw.mean()), 0.0, 365.0)
        labels.append(f"{name}_var")
        cols.append(raw)
    return labels, np.stack(cols, axis=1)


def run_steady(out: Path, small: bool, lib):
    days = [0, 12, 25, 40, 98] if small else [0, 5, 12, 25, 30, 40, 60, 98, 120, 181, 191]
    months = [0, 1] if small else [0, 1, 3, 6]
    seeds = [1] if small else [1, 2, 3]
    years = 10 if small else 100
    g = Banks(Grid(len(months), len(days), 100.0), classes=(RIPARIAN,), site_fraction=np.ones(1),
              precip=750.0, class_overrides={"scour": 0.0})
    g.depth = np.full((len(months), 12), 0.5)
    for i, n in enumerate(months):
        g.depth[i, WET_SEASON[0]:WET_SEASON[0] + n] = 0.1
    g.class_overrides["flood_days"] = np.array(days, float)[:, None]
    arms = (
        ("library", "library", False, {}),
        ("fnr_checked", "fnr_checked", False, {}),
        ("elm_only", "library", False, {"elm": 11.0}),
        ("birch_only", "library", False, {"birch": 30.5}),
        ("elm_low", "fnr_checked", False, {"elm": 3.5}),
        ("elm_high", "fnr_checked", False, {"elm": 23.5}),
        ("lib_entry", "library", True, {}),
        ("fnr_entry", "fnr_checked", True, {}),
    )
    if small:
        arms = arms[:4]
    with (out / "steady.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "seed", "months", "days", "stems", "ba", *lib.names])
        runners = {}
        for name, fl_mode, fl_ent, overrides in arms:
            key = (fl_mode, fl_ent)
            if key not in runners:
                runners[key] = runner("bins", g, lib=lib, seed_rain=1.0, disturbance="none",
                                      flood_limits=fl_mode, flood_entry=fl_ent)
            r = runners[key]
            params = r.params.copy()
            if overrides:
                lim = np.array(params["flood_lim"])
                for k, v in overrides.items():
                    lim[lib.names.index(k)] = v
                params["flood_lim"] = lim
            for seed in seeds:
                _, raw, area = r.run(range(years), seed=seed, params=params)
                assert np.all(area == 10000) and np.isfinite(raw).all()
                for i, m in enumerate(months):
                    for j, d in enumerate(days):
                        stems, ba = raw[-1, i, j, 0, :, :2].T
                        shares = ba / ba.sum() if ba.sum() else np.full_like(ba, np.nan)
                        w.writerow([name, seed, m, d, float(stems.sum()), float(ba.sum()), *shares])


def run_adults(out: Path, small: bool, lib):
    days = [0, 40, 98] if small else [0, 12, 40, 60, 98, 120, 181]
    months = [0, 1] if small else [0, 1, 3, 6]
    seeds = [1] if small else [1, 2, 3]
    start = 10 if small else 100
    g = RaisedWater(Grid(len(months), len(days), 100.0), classes=(RIPARIAN,), site_fraction=np.ones(1),
                    precip=750.0, class_overrides={"scour": 0.0, "flood_days": np.array(days, float)[:, None]})
    g.start = start
    g.depth = np.full((len(months), 12), 0.5)
    for i, n in enumerate(months):
        g.depth[i, WET_SEASON[0]:WET_SEASON[0] + n] = 0.1
    arms = (
        ("lib_months", "library", "months"),
        ("fnr_months", "fnr_checked", "months"),
        ("lib_square", "library", "flood_square"),
        ("fnr_square", "fnr_checked", "flood_square"),
    )
    starts = {}
    with (out / "adults.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "seed", "year", "months", "days", "stems", "ba", *lib.names])
        for name, fl_mode, ramp in arms:
            r = runner("bins", g, lib=lib, seed_rain=1.0, disturbance="none",
                       flood_limits=fl_mode, wet_ramp=ramp)
            for seed in seeds:
                _, raw, area = r.run(range(start + 7), seed=seed)
                assert np.all(area == 10000) and np.isfinite(raw).all()
                init = np.asarray(raw[start - 1])
                np.testing.assert_array_equal(starts.setdefault(seed, init), init)
                for year in (0, 1, 7):
                    for i, m in enumerate(months):
                        for j, d in enumerate(days):
                            stems, ba = raw[start + year - 1, i, j, 0, :, :2].T
                            shares = ba / ba.sum() if ba.sum() else np.full_like(ba, np.nan)
                            w.writerow([name, seed, year, m, d, float(stems.sum()), float(ba.sum()), *shares])


def run_regimes(out: Path, small: bool, lib):
    years = 10 if small else 100
    months = [0] if small else [0, 1]
    seeds = [1] if small else [1, 2, 3]
    labels, series = make_regime_series(years)
    # Save realized series statistics
    with (out / "regime_stats.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["regime", "mean", "p50", "p90", "max", "frac_zero"])
        for j, lab in enumerate(labels):
            s = series[:, j]
            w.writerow([lab, float(s.mean()), float(np.median(s)), float(np.quantile(s, 0.9)),
                        float(s.max()), float((s < 1.0).mean())])
    g = VariableBanks(Grid(len(months), len(labels), 100.0), classes=(RIPARIAN,), site_fraction=np.ones(1),
                      precip=750.0, class_overrides={"scour": 0.0})
    g.depth = np.full((len(months), 12), 0.5)
    for i, n in enumerate(months):
        g.depth[i, WET_SEASON[0]:WET_SEASON[0] + n] = 0.1
    g.series = series
    arms = (
        ("library", "library", {}),
        ("fnr_checked", "fnr_checked", {}),
        ("elm_low", "fnr_checked", {"elm": 3.5}),
        ("elm_high", "fnr_checked", {"elm": 23.5}),
    )
    with (out / "regimes.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "seed", "months", "regime", "stems", "ba", *lib.names])
        runners = {}
        for name, fl_mode, overrides in arms:
            if fl_mode not in runners:
                runners[fl_mode] = runner("bins", g, lib=lib, seed_rain=1.0, disturbance="none", flood_limits=fl_mode)
            r = runners[fl_mode]
            params = r.params.copy()
            if overrides:
                lim = np.array(params["flood_lim"])
                for k, v in overrides.items():
                    lim[lib.names.index(k)] = v
                params["flood_lim"] = lim
            for seed in seeds:
                _, raw, area = r.run(range(years), seed=seed, params=params)
                assert np.all(area == 10000) and np.isfinite(raw).all()
                for i, m in enumerate(months):
                    for j, lab in enumerate(labels):
                        stems, ba = raw[-1, i, j, 0, :, :2].T
                        shares = ba / ba.sum() if ba.sum() else np.full_like(ba, np.nan)
                        w.writerow([name, seed, m, lab, float(stems.sum()), float(ba.sum()), *shares])


def run_rare_class(out: Path, small: bool, lib):
    """Built-in agreement.rare_class riparian bench (1% strip at 40 flood days, 2Dt dispersal, founders only)."""
    n, seeds, years = (4, [1], 30) if small else (8, [1, 2, 3], 300)
    spec = lib.names.index("white_willow")
    with (out / "rare_class.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "strip", "seed", "ww_persist", "taxa_per_cell", "rip_stems_ha", "rip_ba_m2ha", *lib.names])
        for arm in ("library", "fnr_checked"):
            for strip in (0.0, 0.01):
                g = SyntheticGround(Grid(n, n, 100.0), t_mean=9.0, precip=750.0, classes=(UPLAND, RIPARIAN),
                                    site_fraction=np.array([1.0 - strip, strip]))
                run = runner("bins", g, lib=lib, dispersal="two_dt", edges="wrapped", support_m=300.0,
                             flood_limits=arm)
                st0 = founders(run, run.init_state())
                fn = jax.jit(jax.vmap(run._scan_impl, in_axes=(0, None, None, None, 0, None)))
                state = jax.tree.map(lambda x: jnp.broadcast_to(x, (len(seeds),) + x.shape), st0)
                for start in range(0, years, run.chunk):
                    yrs = range(start, min(start + run.chunk, years))
                    state, (raw, _) = fn(state, run.forcing(yrs), jnp.arange(yrs.start, yrs.stop), run.params,
                                         jnp.asarray(seeds, jnp.uint32), run.gcell)
                stems = np.asarray(state["n"]).sum(-1)  # (seed, y, x, class, taxon)
                alive = stems.sum(-2) > 0
                raw_last = np.asarray(raw)[:, -1]  # (seed, y, x, class, taxon, R)
                for k, seed in enumerate(seeds):
                    ww = float(alive[k, ..., spec].mean())
                    taxa = float(alive[k].sum(-1).mean())
                    if strip > 0:
                        rip_area_ha = n * n * strip  # 1 ha cells * strip fraction
                        rip_stems = float(raw_last[k, ..., 1, :, 0].sum() / rip_area_ha)
                        rip_ba_t = raw_last[k, ..., 1, :, 1].sum((0, 1))
                        rip_ba = float(rip_ba_t.sum() / rip_area_ha)
                        shares = rip_ba_t / rip_ba_t.sum() if rip_ba_t.sum() > 0 else np.full(len(lib.names), np.nan)
                    else:
                        rip_stems, rip_ba = 0.0, 0.0
                        shares = np.full(len(lib.names), np.nan)
                    w.writerow([arm, strip, seed, ww, taxa, rip_stems, rip_ba, *shares])


def main():
    small = "--small" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--small"]
    if not args:
        sys.exit("usage: uv run python experiments/flood_fnr.py <out_dir> [--small]")
    out = Path(args[0])
    out.mkdir(parents=True, exist_ok=True)
    lib = load("british15+riparian")
    for label, fn in (("steady", run_steady), ("adults", run_adults), ("regimes", run_regimes), ("rare_class", run_rare_class)):
        t0 = time.time()
        fn(out, small, lib)
        print(f"{label}: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
