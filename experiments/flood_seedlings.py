"""Building #11. Measure how applying flood and saturation mortality to the seedling bank
(Config.seedling_flood = "none" | "hazard" | "gate" under seedling_stage=True) changes
floodplain regeneration across:
  1. Dry-year-then-flood shocks (year 0 dry, years 1..24 flooded across durations and saturation)
  2. Rank-matched variable FNR Table 1 floodplains (independent vs AR(1) wet spells on matched
     cell IDs; drained vs variable saturation; lowland vs hill seedling pace; direct vs
     direct_or_flood; plus flood_entry=True, wet_years=3, and bins cross-check)
  3. A 1% variable-flood riparian strip receiving upland seed via 2Dt dispersal.

uv run python experiments/flood_seedlings.py <out_dir> [--small]
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np
from flood_wet_persist import SpatioTemporalBanks, make_rank_matched_regimes

from weald.bench.agreement import RIPARIAN, UPLAND
from weald.bench.common import runner
from weald.core.model import RAW
from weald.ground.contract import Grid
from weald.ground.synthetic import SyntheticGround
from weald.processes.rates import WET_SEASON
from weald.taxa.library import load

I_STEMS = RAW.index("stems")
I_BA = RAW.index("ba")
I_REC = RAW.index("recruits")


class DryThenFloodGrid(SyntheticGround):
    """Year 0 dry (0 flood days, 0.5 m water depth); years >= 1 at per-col flood days and per-row saturated months."""

    def __init__(self, *args, months=(), days=(), **kwargs):
        super().__init__(*args, **kwargs)
        self.months = tuple(months)
        self.days = tuple(days)

    def forcing(self, years):
        f = super().forcing(years)
        ys = np.asarray(list(years), int)
        ny, nx = len(self.months), len(self.days)
        fd = np.zeros((len(ys), ny, nx, 1), float)
        wd = np.full((len(ys), ny, nx, 1, 12), 0.5, float)
        a = WET_SEASON[0]
        wet_y = ys >= 1
        fd[wet_y] = np.asarray(self.days, float)[None, None, :, None]
        for i, n_mo in enumerate(self.months):
            if n_mo > 0:
                wd[wet_y, i, :, :, a : a + n_mo] = 0.1
        return f | {"flood_days": fd, "water_depth": wd}


def run_shock(out: Path, small: bool, lib):
    """Year 0 dry with seed_rain_years=1, then 24 consecutive years of flooding/saturation."""
    months = (0, 6) if small else (0, 1, 6)
    days = (12.0, 40.0, 150.0) if small else (12.0, 40.0, 98.0, 150.0, 200.0)
    seeds = [1] if small else [1, 2, 3]
    years = 16 if small else 25
    g = DryThenFloodGrid(Grid(len(months), len(days), 100.0), classes=(RIPARIAN,), site_fraction=np.ones(1),
                         precip=750.0, class_overrides={"scour": 0.0}, months=months, days=days)
    common = dict(lib=lib, patch_m2=900.0, slots=1536, seed_rain=50.0, seed_rain_years=1,
                  seedling_stage=True, seedling_end="lowland", young_end="low", count_once=True,
                  establishment="counted_young", entry_cap="none", disturbance="none",
                  flood_limits="fnr_checked", wet_days="direct_or_flood")
    with (out / "shock.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "seed", "months", "days", "rec_total_ha", "stems_end_ha", "ba_end",
                    *[f"rec_{t}" for t in lib.names], *[f"ba_sh_{t}" for t in lib.names]])
        for mode in ("none", "hazard", "gate"):
            r = runner("individuals", g, seedling_flood=mode, **common)
            for seed in seeds:
                _, raw, area = r.run(range(years), seed=seed)
                assert np.isfinite(raw).all() and not r.slot_cap_hit, f"shock cap hit in {mode} seed {seed}"
                raw = np.asarray(raw)
                # raw is already per-cell (1 ha = 10000 m2) in runner? Verify via area:
                # Wait: Model.observe scales individuals by cell_area / stand_area -> per cell (1 ha for 100 m cell).
                assert np.all(area == 10000)
                rec_cum = raw[1:, ..., 0, :, I_REC].sum(axis=0)  # (ny, nx, T)
                st_end = raw[-1, ..., 0, :, I_STEMS]
                ba_end = raw[-1, ..., 0, :, I_BA]
                for i, m in enumerate(months):
                    for j, d in enumerate(days):
                        ba_tot = float(ba_end[i, j].sum())
                        shares = ba_end[i, j] / ba_tot if ba_tot > 0 else np.full(len(lib.names), np.nan)
                        w.writerow([mode, seed, m, d, float(rec_cum[i, j].sum()), float(st_end[i, j].sum()),
                                    ba_tot, *[float(x) for x in rec_cum[i, j]], *[float(x) for x in shares]])


def _depth_series(series: np.ndarray, sat_rows: tuple[str, ...]) -> np.ndarray:
    years, nx = series.shape
    ny = len(sat_rows)
    depth = np.full((years, ny, nx, 12), 0.5, float)
    a = WET_SEASON[0]
    for i, label in enumerate(sat_rows):
        if label.endswith("mo"):
            n_mo = int(label[:-2])
            if n_mo > 0:
                depth[:, i, :, a : a + n_mo] = 0.1
        else:  # var_sat: 0, 1 or 2 saturated months per year following annual flood terciles
            for j in range(nx):
                s = series[:, j]
                q1, q2 = np.quantile(s, [1 / 3, 2 / 3])
                for t in range(years):
                    n_mo = 2 if s[t] > q2 else (1 if s[t] > q1 else 0)
                    if n_mo > 0:
                        depth[t, i, j, a : a + n_mo] = 0.1
    return depth


def run_regimes(out: Path, small: bool, lib):
    """Variable FNR Table 1 floodplains: factorial over seedling_flood x seedling_end x wet_days + interactions."""
    years = 25 if small else 100
    hseeds = (101,) if small else (101, 202, 303)
    seeds = [1] if small else [1, 2, 3]
    sat_rows = ("0mo", "var_sat")
    meta, series = make_rank_matched_regimes(years, history_seeds=hseeds)
    depth_series = _depth_series(series, sat_rows)
    ny = len(sat_rows)

    # (arm_name, rep, extra_cfg)
    arms = [
        # Main lowland direct_or_flood
        ("low_dof_none", "individuals", dict(seedling_end="lowland", wet_days="direct_or_flood", seedling_flood="none")),
        ("low_dof_haz", "individuals", dict(seedling_end="lowland", wet_days="direct_or_flood", seedling_flood="hazard")),
        ("low_dof_gate", "individuals", dict(seedling_end="lowland", wet_days="direct_or_flood", seedling_flood="gate")),
        # Main lowland direct
        ("low_dir_none", "individuals", dict(seedling_end="lowland", wet_days="direct", seedling_flood="none")),
        ("low_dir_haz", "individuals", dict(seedling_end="lowland", wet_days="direct", seedling_flood="hazard")),
        ("low_dir_gate", "individuals", dict(seedling_end="lowland", wet_days="direct", seedling_flood="gate")),
        # Hill pace (longer residence in sdl: 9-56 yr) under direct_or_flood
        ("hill_dof_none", "individuals", dict(seedling_end="hill", wet_days="direct_or_flood", seedling_flood="none")),
        ("hill_dof_haz", "individuals", dict(seedling_end="hill", wet_days="direct_or_flood", seedling_flood="hazard")),
        ("hill_dof_gate", "individuals", dict(seedling_end="hill", wet_days="direct_or_flood", seedling_flood="gate")),
        # Interactions on lowland direct_or_flood: Frye & Grosse flood_entry=True (+ trial_entry) and adult wet_years=3
        ("low_dof_gate_fe", "individuals", dict(seedling_end="lowland", wet_days="direct_or_flood", seedling_flood="gate", flood_entry=True)),
        ("low_te_gate_fe", "individuals", dict(seedling_end="lowland", wet_days="trial_entry", seedling_flood="gate", flood_entry=True)),
        ("low_dof_none_wy3", "individuals", dict(seedling_end="lowland", wet_days="direct_or_flood", seedling_flood="none", wet_years=3)),
        ("low_dof_haz_wy3", "individuals", dict(seedling_end="lowland", wet_days="direct_or_flood", seedling_flood="hazard", wet_years=3)),
        ("low_dof_gate_wy3", "individuals", dict(seedling_end="lowland", wet_days="direct_or_flood", seedling_flood="gate", wet_years=3)),
        # Bins cross-check (lowland, direct_or_flood)
        ("bins_dof_none", "bins", dict(seedling_end="lowland", wet_days="direct_or_flood", seedling_flood="none")),
        ("bins_dof_haz", "bins", dict(seedling_end="lowland", wet_days="direct_or_flood", seedling_flood="hazard")),
        ("bins_dof_gate", "bins", dict(seedling_end="lowland", wet_days="direct_or_flood", seedling_flood="gate")),
    ]
    if small:
        arms = [a for a in arms if a[0] in ("low_dof_none", "low_dof_haz", "low_dof_gate", "low_dof_gate_fe", "low_te_gate_fe", "bins_dof_none", "bins_dof_gate")]

    pairs = [(reg, hs) for reg, corr, hs in meta if corr == "indep"]
    corrs = ("indep",) if small else ("indep", "spells")
    g = SpatioTemporalBanks(Grid(ny, len(pairs), 100.0), classes=(RIPARIAN,), site_fraction=np.ones(1),
                            precip=750.0, class_overrides={"scour": 0.0})
    g.depth = np.full((ny, 12), 0.5)
    init_cols = [meta.index((reg, corrs[0], hs)) for reg, hs in pairs]
    g.series = series[:, init_cols]
    g.depth_series = depth_series[:, :, init_cols]

    with (out / "regimes.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "seed", "sat_row", "regime", "corr", "hseed", "stems", "ba", *lib.names])
        for name, rep, extra in arms:
            cfg = dict(lib=lib, seed_rain=10.0, disturbance="none",
                       seedling_stage=True, young_end="low", count_once=True,
                       establishment="counted_young", entry_cap="none",
                       flood_limits="fnr_checked") | extra
            if rep == "individuals":
                cfg |= dict(patch_m2=900.0, slots=1536)
            r = runner(rep, g, **cfg)
            for corr in corrs:
                columns = [meta.index((reg, corr, hs)) for reg, hs in pairs]
                g.series = series[:, columns]
                g.depth_series = depth_series[:, :, columns]
                for seed in seeds:
                    _, raw, area = r.run(range(years), seed=seed)
                    assert np.all(area == 10000) and np.isfinite(raw).all()
                    if rep == "individuals":
                        assert not r.slot_cap_hit, f"slot cap hit in {name} corr={corr} seed={seed}"
                    for i, srow in enumerate(sat_rows):
                        for j, (reg, hs) in enumerate(pairs):
                            stems, ba = raw[-1, i, j, 0, :, :2].T
                            ba_tot = float(ba.sum())
                            shares = ba / ba_tot if ba_tot > 0 else np.full_like(ba, np.nan)
                            w.writerow([name, seed, srow, reg, corr, hs, float(stems.sum()), ba_tot, *shares])


class _VarStripGround:
    """Wrap 2-class (UPLAND, RIPARIAN) ground to drive riparian class with variable lower_hw flood days + tercile saturation."""

    def __init__(self, g, series: np.ndarray):
        self.g = g
        self.series = np.asarray(series, float)
        self.q1, self.q2 = np.quantile(self.series, [1 / 3, 2 / 3])

    def __getattr__(self, k):
        return getattr(self.g, k)

    def forcing(self, years):
        f = self.g.forcing(years)
        ys = np.asarray(list(years), int)
        sf = np.asarray(f["site_fraction"])
        fd = np.zeros(sf.shape, float)
        wd = np.full(sf.shape + (12,), 0.5, float)
        s = self.series[ys]
        fd[..., 1] = s.reshape((-1,) + (1,) * (sf.ndim - 2))
        a = WET_SEASON[0]
        for k, val in enumerate(s):
            n_mo = 2 if val > self.q2 else (1 if val > self.q1 else 0)
            if n_mo > 0:
                wd[k, ..., 1, a : a + n_mo] = 0.1
        return f | {"flood_days": fd, "water_depth": wd}


def run_strip(out: Path, small: bool, lib):
    """1% riparian strip (annual scour 0.03) fed by 99% upland wood via 2Dt dispersal under variable lower_hw flooding."""
    n = 3 if small else 4
    years = 25 if small else 100
    seeds = [1] if small else [1, 2, 3]
    hseeds = (101,) if small else (101, 202, 303)
    meta, series = make_rank_matched_regimes(years, history_seeds=hseeds)
    base_g = SyntheticGround(Grid(n, n, 100.0), t_mean=9.0, precip=750.0,
                             classes=(UPLAND, RIPARIAN), site_fraction=np.array([0.99, 0.01]))
    g = _VarStripGround(base_g, series[:, meta.index(("lower_hw", "indep", hseeds[0]))])
    with (out / "strip.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "hseed", "seed", "cls", "stems_ha", "ba_m2ha", *lib.names])
        for mode in ("none", "hazard", "gate"):
            r = runner("individuals", g, lib=lib, patch_m2=900.0, slots=1536,
                       seed_rain=10.0, seed_rain_years=5, dispersal="two_dt", edges="wrapped", support_m=300.0,
                       seedling_stage=True, seedling_end="lowland", young_end="low", count_once=True,
                       establishment="counted_young", entry_cap="none", disturbance="none",
                       flood_limits="fnr_checked", wet_days="direct_or_flood", seedling_flood=mode)
            for hs in hseeds:
                s_lower = series[:, meta.index(("lower_hw", "indep", hs))]
                g.series = np.asarray(s_lower, float)
                g.q1, g.q2 = np.quantile(g.series, [1 / 3, 2 / 3])
                for seed in seeds:
                    _, raw, area = r.run(range(years), seed=seed)
                    assert np.isfinite(raw).all() and not r.slot_cap_hit, f"strip cap hit in {mode} hseed {hs} seed {seed}"
                    raw_last = np.asarray(raw)[-1]  # (n, n, 2, T, R)
                    for c, cname, frac in ((0, "upland", 0.99), (1, "riparian", 0.01)):
                        area_ha = n * n * frac
                        stems_ha = float(raw_last[:, :, c, :, I_STEMS].sum() / area_ha)
                        ba_t = raw_last[:, :, c, :, I_BA].sum(axis=(0, 1))
                        ba_ha = float(ba_t.sum() / area_ha)
                        shares = ba_t / ba_t.sum() if ba_t.sum() > 0 else np.full(len(lib.names), np.nan)
                        w.writerow([mode, hs, seed, cname, stems_ha, ba_ha, *shares])


def main():
    small = "--small" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--small"]
    if not args:
        sys.exit("usage: uv run python experiments/flood_seedlings.py <out_dir> [--small]")
    out = Path(args[0])
    out.mkdir(parents=True, exist_ok=True)
    lib = load("british15")
    t0 = time.time()
    for label, fn in (("shock", run_shock), ("regimes", run_regimes), ("strip", run_strip)):
        t1 = time.time()
        fn(out, small, lib)
        print(f"{label}: {time.time() - t1:.1f}s", flush=True)
    print(f"total: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
