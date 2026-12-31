"""Building, #82. Paired coupled comparison of forclim_draw (forclim, stabilize, full_access).

Run with:
  uv run python experiments/forclim_draw_coupled.py pilot            # quick 50-yr local sanity check
  uv run python experiments/forclim_draw_coupled.py grow OUT.json [stage]
  uv run python experiments/forclim_draw_coupled.py tell OUT.json

Stages: all (default) | britain_bins | britain_boxes | gradient | reserves_bins | reserves_boxes.
Covers four coupled benches across 3 paired seeds (1, 2, 3):
  1. britain_bins: 35 British sites (550-1200 mm x 0.1-1.5 m, 10 C, amp 6.5 C), default bins, 400 yr.
  2. britain_boxes: 24 British sites (550-1000 mm x 0.1-1.0 m, 10 C, amp 6.5 C), boxes single trees, 300 yr.
  3. gradient: full 77-site bench/agreement.py gradient (50 climate + 27 British), default bins, 800 yr.
  4. reserves_bins & reserves_boxes: Hülsmann 20 BUILD plots ONLY (part=="build", weald_share>=0.8,
     ODbL 1.0, checks/data/odbl/README.md) at 1.0 m (amp 6 C) and 0.3 m (amp 9 C), 500 yr.
     Test and sealed reserves are never opened, scored, or printed.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "checks"))

RULES = ("forclim", "stabilize", "full_access")
SEEDS = (1, 2, 3)
BRIT_RAINS = (550, 700, 850, 1000, 1200)
BRIT_DEPTHS = (0.1, 0.2, 0.3, 0.5, 0.8, 1.0, 1.5)
BOX_RAINS = (550, 700, 850, 1000)
BOX_DEPTHS = (0.1, 0.2, 0.3, 0.5, 0.8, 1.0)
LEAD = {
    ("Pfynwald", "1"): "pine",
    ("Pfynwald", "2"): "pine",
    ("Vorm Stein", "3"): "pine",
    ("Weidel", "1"): "pine",
    ("Thurspitz", "2"): "ash",
}


def _swap_ground(run, g):
    """Attach a new ground of the same grid/classes to an already-compiled Runner."""
    run.ground = g
    run._static = g.static()
    run._hist = {}
    run._last_stop = None
    run._last_state = None
    run.slot_cap_hit = False


def _site_summary(df, n_sites: int, last: int, taxa_names: list[str]) -> dict:
    """Per-seed, per-site BA, stems, and taxon BA shares averaged over the last `last` years."""
    df = df[df["year"] > df["year"].max() - last]
    per = df.groupby(["member", "y", "taxon"], observed=True)[["ba_m2ha", "stems_ha"]].mean().reset_index()
    tot = per.groupby(["member", "y"])[["ba_m2ha", "stems_ha"]].sum()
    members = sorted(df["member"].unique())
    ba = np.zeros((len(members), n_sites))
    stems = np.zeros((len(members), n_sites))
    shares = np.zeros((len(members), n_sites, len(taxa_names)))
    t_idx = {t: i for i, t in enumerate(taxa_names)}
    for m_i, m in enumerate(members):
        for y in range(n_sites):
            if (m, y) in tot.index:
                ba[m_i, y] = float(tot.loc[(m, y), "ba_m2ha"])
                stems[m_i, y] = float(tot.loc[(m, y), "stems_ha"])
        sub = per[per["member"] == m]
        for row in sub.itertuples(index=False):
            y = int(row.y)
            tot_ba = ba[m_i, y]
            if tot_ba > 0:
                shares[m_i, y, t_idx[row.taxon]] = float(row.ba_m2ha) / tot_ba
    return {"ba": ba.tolist(), "stems": stems.tolist(), "shares": shares.tolist()}


def run_britain_bins(pilot: bool = False) -> dict:
    from weald.bench.agreement import batch_table
    from weald.bench.common import SEED_RAIN, runner
    from weald.ground.synthetic import SyntheticGround

    t0 = time.perf_counter()
    sites = [
        {"t_mean": 10.0, "t_amp": 6.5, "precip": float(p), "soil_depth": float(d)}
        for p in BRIT_RAINS
        for d in BRIT_DEPTHS
    ]
    patches, years, last, seeds = (2, 50, 20, [1]) if pilot else (8, 400, 100, list(SEEDS))
    out = {"sites": sites, "seeds": seeds, "years": years, "patches": patches, "arms": {}}
    r = None
    taxa_names = None
    for rule in RULES:
        g = SyntheticGround.sites(sites, patches=patches, forclim_draw=rule)
        aet_pet = g.forcing(range(1))["aet_pet_tm"][0, :, 0, 1].tolist()
        if r is None:
            r = runner("bins", g, seed_rain=SEED_RAIN, observe="row")
            taxa_names = list(r.lib.names)
        else:
            _swap_ground(r, g)
        df = batch_table(r, range(years), seeds)
        out["arms"][rule] = {"aet_pet_tm": aet_pet} | _site_summary(df, len(sites), last, taxa_names)
    out["taxa"] = taxa_names
    out["runtime_s"] = round(time.perf_counter() - t0, 2)
    return out


def run_britain_boxes(pilot: bool = False) -> dict:
    from weald.bench.common import boxes_runner, taxa
    from weald.ground.contract import DEFAULT_CLASSES, Grid
    from weald.ground.synthetic import SyntheticGround
    from weald.processes import rates
    from weald.run.boxes import BOXES, HASH

    # Only storm_spread changed since 25ba8cbe. We set it to zero below.
    assert HASH == "e27d3e5a"
    t0 = time.perf_counter()
    sites = [
        {"t_mean": 10.0, "t_amp": 6.5, "precip": float(p), "soil_depth": float(d)}
        for p in BOX_RAINS
        for d in BOX_DEPTHS
    ]
    patches, years, read_years, seeds = (
        (2, 50, (25, 50), [1]) if pilot else (4, 300, tuple(range(200, 301, 25)), list(SEEDS))
    )
    lib = taxa()
    moist = next(c for c in DEFAULT_CLASSES if c.name == "moist")
    slots = 2048
    ha_per_site = patches * BOXES["patch_m2"] / 1e4

    class BoxGrid(SyntheticGround):
        def forcing(self, yrs):
            f = super().forcing(yrs)
            one = np.ones_like(f["gdd5"])
            arrivals = np.broadcast_to(rates.SEED_HALF, (*self.grid.shape, len(lib.names)))
            return f | {
                "gyc_share": one,
                "dams": one * 11.0,
                "gust": np.full(one.shape + (1,), 10.0),
                "gust_50": np.full(one.shape + (1,), 36.0),
                "seed_in": np.broadcast_to(arrivals, (len(yrs),) + arrivals.shape).copy(),
            }

    out = {
        "sites": sites,
        "seeds": seeds,
        "years": years,
        "patches": patches,
        "slots": slots,
        "taxa": list(lib.names),
        "arms": {},
    }
    r = None
    for rule in RULES:
        g = BoxGrid(
            Grid(len(sites), patches, 100.0),
            classes=(moist,),
            t_mean=np.array([s["t_mean"] for s in sites])[:, None],
            t_amp=np.array([s["t_amp"] for s in sites])[:, None],
            precip=np.array([s["precip"] for s in sites])[:, None],
            soil_depth=np.array([s["soil_depth"] for s in sites])[:, None],
            forclim_draw=rule,
        )
        aet_pet = g.forcing(range(1))["aet_pet_tm"][0, :, 0, 0].tolist()
        if r is None:
            r = boxes_runner(
                g,
                lib=lib,
                young_end="low",
                seedling_end="lowland",
                bog="none",
                drought_slopes="thornthwaite",
                light_even=True,
                seed_rain=0.0,
                chunk=25,
                compact=False,
                changes={"slots": slots, "dispersal": "none", "disturbance": "none", "storm_spread": 0.0},
            )
        else:
            _swap_ground(r, g)
        p = r.model.live(r.params)
        ba = np.zeros((len(seeds), len(sites)))
        stems = np.zeros((len(seeds), len(sites)))
        shares = np.zeros((len(seeds), len(sites), len(lib.names)))
        sampled_max_slots = 0
        for s_i, seed in enumerate(seeds):
            st, y0 = r.init_state(seed), 0
            acc_ba = np.zeros((len(sites), len(lib.names)))
            acc_stems = np.zeros(len(sites))
            for y in read_years:
                st, _, _ = r.run(range(y0, y), seed=seed, state=st)
                y0 = y
                used = int((np.asarray(st["n"]) > 0).sum(axis=-1).max())
                sampled_max_slots = max(sampled_max_slots, used)
                h, n, q, _ = r.model._elements(st, p)
                d = np.asarray(rates.stem_dbh(h, q))
                n_arr = np.broadcast_to(np.asarray(n), d.shape)
                alive = d >= 7.0
                kinds = np.asarray(r.model._per_taxon(st, alive * n_arr * np.pi * (d / 200.0) ** 2)) / ha_per_site
                acc_ba += kinds.sum(axis=(1, 2))
                acc_stems += (alive * n_arr).sum(axis=(1, 2, 3)) / ha_per_site
            acc_ba /= len(read_years)
            acc_stems /= len(read_years)
            tot_ba = acc_ba.sum(axis=-1)
            ba[s_i] = tot_ba
            stems[s_i] = acc_stems
            shares[s_i] = np.where(tot_ba[:, None] > 0, acc_ba / np.maximum(tot_ba[:, None], 1e-12), 0.0)
        out["arms"][rule] = {
            "aet_pet_tm": aet_pet,
            "sampled_max_slots": sampled_max_slots,
            "ba": ba.tolist(),
            "stems": stems.tolist(),
            "shares": shares.tolist(),
        }
    out["runtime_s"] = round(time.perf_counter() - t0, 2)
    return out


def run_gradient(pilot: bool = False) -> dict:
    from weald.bench.agreement import batch_table, site_stats, taxon_shares
    from weald.bench.common import SEED_RAIN, gradient_sites, runner
    from weald.bench.harness import score
    from weald.bench.patterns import CLOSED_BA, gradient_targets
    from weald.ground.synthetic import SyntheticGround

    t0 = time.perf_counter()
    sites, _ = gradient_sites(quick=pilot)
    patches, years, last, seeds = (2, 80, 30, [1]) if pilot else (8, 800, 100, list(SEEDS))
    targets = gradient_targets(sites)
    out = {"sites": sites, "seeds": seeds, "years": years, "patches": patches, "arms": {}}
    r = None
    taxa_names = None
    for rule in RULES:
        g = SyntheticGround.sites(sites, patches=patches, forclim_draw=rule)
        aet_pet = g.forcing(range(1))["aet_pet_tm"][0, :, 0, 1].tolist()
        if r is None:
            r = runner("bins", g, seed_rain=SEED_RAIN, observe="row")
            taxa_names = list(r.lib.names)
        else:
            _swap_ground(r, g)
        df = batch_table(r, range(years), seeds)
        res, summ = score(df, targets)
        st = site_stats(df, last)
        sh = taxon_shares(df, last)
        brit_closed = {}
        for d in sorted({s["soil_depth"] for s in sites if s.get("set") == "british"}):
            idx = [i for i, s in enumerate(sites) if s.get("set") == "british" and s["soil_depth"] == d]
            sub = st[st["y"].isin(idx)].groupby("y")["ba_m2ha"].mean()
            brit_closed[str(d)] = int((sub >= CLOSED_BA).sum())
        target_rows = [
            {
                "target": row.target,
                "value": row.value if isinstance(row.value, str) else round(float(row.value), 2),
                "in_range": bool(row.in_range),
            }
            for row in res.itertuples()
        ]
        dom_by_site = [
            st[st["y"] == i]["dominant"].mode().iloc[0] if len(st[st["y"] == i]) else "none"
            for i in range(len(sites))
        ]
        out["arms"][rule] = {
            "aet_pet_tm": aet_pet,
            "score": int(summ["score"]),
            "n_targets": int(summ["n_targets"]),
            "huber": summ["huber"],
            "brit_closed": brit_closed,
            "targets": target_rows,
            "dominants": dom_by_site,
            "mean_n_eff": round(float(sh["n_eff"].mean()), 3),
        } | _site_summary(df, len(sites), last, taxa_names)
    out["taxa"] = taxa_names
    out["runtime_s"] = round(time.perf_counter() - t0, 2)
    return out


def _build_plots(pilot: bool):
    import card2

    from weald.cards import Data

    # Strictly BUILD part only (dev-panel, building); test and sealed never opened.
    build_plots = card2.plots(Data(ROOT / "checks/data", "build"), "build")
    if pilot:
        build_plots = [r for r in build_plots if (r["reserve"], r["plot"]) in {("Pfynwald", "1"), ("Franzhorn", "1")}]
    return build_plots


def _plot_meta(build_plots):
    return [
        {
            "reserve": r["reserve"],
            "plot": r["plot"],
            "taxa": r["taxa"].split(";"),
            "lead": LEAD.get((r["reserve"], r["plot"]), "beech"),
            "t_mean": float(r["t_mean"]),
            "precip": float(r["precip"]),
            "obs_stems": float(r["stems_ha"]),
            "obs_dq": float(r["dq_cm"]),
            "obs_ba": float(r["ba_m2_ha"]),
        }
        for r in build_plots
    ]


def run_reserves_bins(pilot: bool = False) -> dict:
    """Group build plots by taxa so each unique taxa set compiles once for all plots, depths, and rules."""
    import card2

    from weald.bench.common import SEED_RAIN, runner
    from weald.ground.synthetic import SyntheticGround
    from weald.processes import rates
    from weald.taxa.library import load

    t0 = time.perf_counter()
    build_plots = _build_plots(pilot)
    seeds = (1,) if pilot else SEEDS
    years = (50,) if pilot else tuple(card2.READ)
    patches = 4 if pilot else card2.PATCHES
    ha = patches * card2.CELL * card2.CELL / 1e4
    by_taxa = defaultdict(list)
    for r in build_plots:
        by_taxa[r["taxa"]].append(r)

    rows = []
    for taxa_key, rs in sorted(by_taxa.items()):
        taxa_list = taxa_key.split(";")
        lib = load("british15").subset(taxa_list)
        # Pack both depths (1.0m and 0.3m) into one grid per taxa; swap ground across the 3 rules.
        site_list = []
        meta = []
        for depth_label in ("1.0m", "0.3m"):
            extra = {"t_amp": 9.0, "soil_depth": 0.3} if depth_label == "0.3m" else {}
            for r in rs:
                site_list.append({"t_mean": float(r["t_mean"]), "precip": float(r["precip"])} | extra)
                meta.append((depth_label, r))
        run = None
        for rule in RULES:
            g = SyntheticGround.sites(site_list, patches=patches, cell_m=card2.CELL, forclim_draw=rule)
            aet_vec = g.forcing(range(1))["aet_pet_tm"][0, :, 0, 1]
            if run is None:
                run = runner("bins", g, lib=lib, seed_rain=SEED_RAIN)
            else:
                _swap_ground(run, g)
            m, p = run.model, run.model.live(run.params)
            for seed in seeds:
                st, y0 = run.init_state(), 0
                acc = [[] for _ in site_list]
                for y in years:
                    st, _, _ = run.run(range(y0, y), seed=seed, state=st)
                    y0 = y
                    h, n, q, _ = m._elements(st, p)
                    d = np.asarray(rates.stem_dbh(h, q))
                    n_arr = np.broadcast_to(np.asarray(n), d.shape)
                    kinds = np.asarray(m._per_taxon(st, (d >= 7.0) * n_arr * np.pi * (d / 200.0) ** 2)) / ha
                    for i in range(len(site_list)):
                        stems, dq, sh20 = card2.stand(n_arr[i].ravel(), d[i].ravel(), ha, 7.0)
                        acc[i].append([float(stems), float(dq), float(sh20)] + [float(x) for x in kinds[i].reshape(-1, len(taxa_list)).sum(0)])
                for i, (depth_label, r_plot) in enumerate(meta):
                    arr = np.array(acc[i]).mean(axis=0)
                    rows.append({
                        "mode": "bins",
                        "depth": depth_label,
                        "rule": rule,
                        "seed": seed,
                        "reserve": r_plot["reserve"],
                        "plot": r_plot["plot"],
                        "taxa": taxa_list,
                        "aet_pet_tm": round(float(aet_vec[i]), 6),
                        "stems": float(arr[0]),
                        "dq": float(arr[1]),
                        "share20": float(arr[2]),
                        "ba_by_taxon": [float(x) for x in arr[3:]],
                        "ba_total": float(arr[3:].sum()),
                    })
    return {"plots": _plot_meta(build_plots), "rows": rows, "runtime_s": round(time.perf_counter() - t0, 2)}


def run_reserves_boxes(pilot: bool = False, depths: tuple[str, ...] = ("1.0m", "0.3m")) -> dict:
    """Reuse one compiled boxes_runner per unique taxa set across all plots, depths, rules, and seeds.
    Deduplicates identical aet_pet_tm values within each (plot, depth, seed) since forclim_draw only
    changes aet_pet_tm in SyntheticGround.forcing()."""
    import card2

    from weald.bench.common import boxes_runner
    from weald.ground.synthetic import SyntheticGround
    from weald.processes import rates
    from weald.run.boxes import BOXES
    from weald.taxa.library import load

    t0 = time.perf_counter()
    build_plots = _build_plots(pilot)
    seeds = (1,) if pilot else SEEDS
    years = (50,) if pilot else tuple(card2.READ)
    ha = card2.STANDS[0] * card2.STANDS[1] * BOXES["patch_m2"] / 1e4
    by_taxa = defaultdict(list)
    for r in build_plots:
        by_taxa[r["taxa"]].append(r)

    def make_ground(site, taxa_list, seed, rule):
        g_base = SyntheticGround.sites([site] * card2.STANDS[0], patches=card2.STANDS[1], cell_m=100.0, forclim_draw=rule)
        moist = [c.name for c in g_base.classes].index("moist")
        C = len(g_base.classes)
        aet_pet = float(g_base.forcing(range(1))["aet_pet_tm"][0, 0, 0, moist])
        wind = dict(card2.WIND)
        crop = [card2.CROP[k] for k in taxa_list]

        def forcing(yrs):
            f = dict(g_base.forcing(yrs))
            f = {k: np.asarray(v)[:, :, :, [moist]] if np.ndim(v) >= 4 and np.shape(v)[3] == C else v for k, v in f.items()}
            cells, g50 = np.shape(f["t_cold"]), wind["gust"]
            spread = g50 / 10.9
            worst = np.array([g50 - 3.9 * spread + np.random.default_rng([seed, 34, y]).gumbel(0.0, spread) for y in yrs])
            return f | {
                "site_fraction": np.ones(cells + (1,)),
                "gust": np.broadcast_to(worst[:, None, None, None], cells + (1,)).copy(),
                "gust_50": np.full(cells + (1,), g50),
                "dams": np.full(cells, wind["dams"]),
                "gyc_share": np.full(cells, wind["share"]),
                "seed_in": np.broadcast_to(crop, cells + (len(taxa_list),)).copy(),
            }

        g = type(
            "ResGround",
            (),
            {
                "grid": g_base.grid,
                "static": g_base.static,
                "accept": g_base.accept,
                "pet_form": g_base.pet_form,
                "classes": (g_base.classes[moist],),
                "forcing": staticmethod(forcing),
            },
        )()
        return g, aet_pet

    rows = []
    for taxa_key, rs in sorted(by_taxa.items()):
        taxa_list = taxa_key.split(";")
        lib = load("british15").subset(taxa_list)
        own = {
            "leaf_crown": tuple(x for x in BOXES["leaf_crown"] if x[0] in taxa_list),
            "drought_keep": tuple(k for k in BOXES["drought_keep"] if k in taxa_list),
            "slots": 3072,
        }
        run = None
        for depth_label in depths:
            extra = {"t_amp": 9.0, "soil_depth": 0.3} if depth_label == "0.3m" else {}
            for r_plot in rs:
                site = {"t_mean": float(r_plot["t_mean"]), "precip": float(r_plot["precip"])} | extra
                cache = {}  # (seed, aet_pet_exact) -> metrics dict
                for rule in RULES:
                    for seed in seeds:
                        g, aet_pet = make_ground(site, taxa_list, seed, rule)
                        ckey = (seed, aet_pet)
                        if ckey in cache:
                            rows.append(cache[ckey] | {"rule": rule})
                            continue
                        if run is None:
                            run = boxes_runner(
                                g,
                                lib=lib,
                                young_end="low",
                                seedling_end="lowland",
                                bog="none",
                                drought_slopes=g.pet_form,
                                edges="wrapped",
                                light_even=True,
                                seed_rain=0.0,
                                changes=own,
                            )
                        else:
                            _swap_ground(run, g)
                        m, p = run.model, run.model.live(run.params)
                        st, y0 = run.init_state(), 0
                        sampled_max_slots = 0
                        acc = []
                        for y in years:
                            st, _, _ = run.run(range(y0, y), seed=seed, state=st)
                            y0 = y
                            sampled_max_slots = max(sampled_max_slots, int((np.asarray(st["n"]) > 0).sum(axis=-1).max()))
                            h, n, q, _ = m._elements(st, p)
                            d = np.asarray(rates.stem_dbh(h, q))
                            n_arr = np.broadcast_to(np.asarray(n), d.shape)
                            kinds = np.asarray(m._per_taxon(st, (d >= 7.0) * n_arr * np.pi * (d / 200.0) ** 2)) / ha
                            stems, dq, sh20 = card2.stand(n_arr.ravel(), d.ravel(), ha, 7.0)
                            acc.append([float(stems), float(dq), float(sh20)] + [float(x) for x in kinds.reshape(-1, len(taxa_list)).sum(0)])
                        arr = np.array(acc).mean(axis=0)
                        rec = {
                            "mode": "boxes",
                            "depth": depth_label,
                            "rule": rule,
                            "seed": seed,
                            "reserve": r_plot["reserve"],
                            "plot": r_plot["plot"],
                            "taxa": taxa_list,
                            "aet_pet_tm": round(aet_pet, 6),
                            "stems": float(arr[0]),
                            "dq": float(arr[1]),
                            "share20": float(arr[2]),
                            "ba_by_taxon": [float(x) for x in arr[3:]],
                            "ba_total": float(arr[3:].sum()),
                            "sampled_max_slots": sampled_max_slots,
                        }
                        cache[ckey] = rec
                        rows.append(rec)
    return {"plots": _plot_meta(build_plots), "rows": rows, "runtime_s": round(time.perf_counter() - t0, 2)}


def grow(out_path: str, stage: str = "all", pilot: bool = False):
    p = Path(out_path)
    data = json.loads(p.read_text()) if p.exists() and stage != "all" else {"pilot": pilot}
    t0 = time.perf_counter()
    stages = {
        "britain_bins": lambda: run_britain_bins(pilot),
        "britain_boxes": lambda: run_britain_boxes(pilot),
        "gradient": lambda: run_gradient(pilot),
        "reserves_bins": lambda: run_reserves_bins(pilot),
        "reserves_boxes": lambda: run_reserves_boxes(pilot),
        "reserves_boxes_1m": lambda: run_reserves_boxes(pilot, depths=("1.0m",)),
        "reserves_boxes_03m": lambda: run_reserves_boxes(pilot, depths=("0.3m",)),
    }
    wanted = ["britain_bins", "britain_boxes", "gradient", "reserves_bins", "reserves_boxes"] if stage == "all" else [stage]
    for name in wanted:
        if name not in stages:
            raise ValueError(f"unknown stage {name!r}; choose from {['all', *stages]}")
        data[name] = stages[name]()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data, indent=2))
        print(f"Finished {name} in {data[name]['runtime_s']}s -> {out_path}", flush=True)
    data["last_run_s"] = round(time.perf_counter() - t0, 2)
    p.write_text(json.dumps(data, indent=2))


def _fmt(arr, nd=2):
    return [round(float(x), nd) for x in arr]


def _sampled_slots(row):
    # Original runs used peak_slots for the same observation-year sample.
    return row["sampled_max_slots"] if "sampled_max_slots" in row else row["peak_slots"]


def tell(path: str):
    from c2_6_sdi import sdi

    data = json.loads(Path(path).read_text())

    for label in ("britain_bins", "britain_boxes"):
        if label not in data:
            continue
        d = data[label]
        sites, taxa = d["sites"], d["taxa"]
        print(f"\n================ {label.upper()} ({d['runtime_s']}s) ================")
        if {"sampled_max_slots", "peak_slots"} & d["arms"]["forclim"].keys():
            print("sampled maximum slots:", {r: _sampled_slots(d["arms"][r]) for r in RULES}, "of", d["slots"])
        base = d["arms"]["forclim"]
        base_ba = np.array(base["ba"])
        base_st = np.array(base["stems"])
        base_sh = np.array(base["shares"])
        shallow = np.array([s["soil_depth"] < 0.8 for s in sites])
        deep = ~shallow
        for rule in RULES:
            arm = d["arms"][rule]
            ba = np.array(arm["ba"])
            st = np.array(arm["stems"])
            sh = np.array(arm["shares"])
            print(f"\n  {rule}: mean BA shallow={ba[:, shallow].mean():.2f}, deep={ba[:, deep].mean():.2f}")
            if rule != "forclim":
                dba = ba - base_ba
                dst = st - base_st
                half_l1 = 0.5 * np.abs(sh - base_sh).sum(-1)
                print(f"    vs forclim SHALLOW: mean dBA/seed={_fmt(dba[:, shallow].mean(1), 2)}, "
                      f"max |dBA|={np.abs(dba[:, shallow]).max():.2f}, max share half-L1={half_l1[:, shallow].max():.3f}, "
                      f"mean dStems/seed={_fmt(dst[:, shallow].mean(1), 1)}")
                print(f"    vs forclim DEEP   : mean dBA/seed={_fmt(dba[:, deep].mean(1), 3)}, "
                      f"max |dBA|={np.abs(dba[:, deep]).max():.3f}, max share half-L1={half_l1[:, deep].max():.3f}, "
                      f"mean dStems/seed={_fmt(dst[:, deep].mean(1), 1)}")
        print("\n  British sites (mean over seeds: aet/pet, BA, stems, top kinds):")
        for i, s in enumerate(sites):
            if s["soil_depth"] in (0.1, 0.2, 0.3, 0.5, 0.8, 1.0) and s["precip"] in (550, 700, 850, 1000):
                parts = []
                for rule in RULES:
                    arm = d["arms"][rule]
                    m_ba = float(np.mean(arm["ba"], 0)[i])
                    m_st = float(np.mean(arm["stems"], 0)[i])
                    m_sh = np.mean(arm["shares"], 0)[i]
                    top = ",".join(f"{taxa[k]}:{m_sh[k]:.0%}" for k in np.argsort(-m_sh)[:2] if m_sh[k] >= 0.05) or "none"
                    parts.append(f"{rule[:3]}={arm['aet_pet_tm'][i]:.3f} {m_ba:4.1f}/{m_st:3.0f}({top})")
                print(f"    P={s['precip']:4.0f} d={s['soil_depth']:.1f}m | " + " | ".join(parts))

    if "gradient" in data:
        g = data["gradient"]
        print(f"\n================ GRADIENT ({g['runtime_s']}s) ================")
        sites = g["sites"]
        is_brit = np.array([s.get("set") == "british" for s in sites])
        is_03 = np.array([s["soil_depth"] < 0.8 for s in sites])
        base_ba = np.array(g["arms"]["forclim"]["ba"])
        base_st = np.array(g["arms"]["forclim"]["stems"])
        base_sh = np.array(g["arms"]["forclim"]["shares"])
        for rule in RULES:
            arm = g["arms"][rule]
            ba = np.array(arm["ba"])
            st = np.array(arm["stems"])
            sh = np.array(arm["shares"])
            forested = int((ba[:, ~is_brit].mean(0) > 1.0).sum())
            print(f"  {rule:11s}: targets={arm['score']}/{arm['n_targets']} huber={arm['huber']} "
                  f"brit_closed={arm['brit_closed']} forested={forested}/{(~is_brit).sum()} "
                  f"grid_mean_BA={ba[:, ~is_brit].mean():.2f} n_eff={arm['mean_n_eff']}")
            if rule != "forclim":
                depths_arr = np.array([s["soil_depth"] for s in sites])
                for lbl, mask in [
                    ("all 0.3-0.5m", is_03),
                    ("all >=1.0m", ~is_03),
                    ("brit 0.3m", is_brit & (depths_arr == 0.3)),
                    ("brit 0.5m", is_brit & (depths_arr == 0.5)),
                    ("brit 1.0m", is_brit & (depths_arr == 1.0)),
                ]:
                    if mask.any():
                        dba = (ba - base_ba)[:, mask]
                        dst = (st - base_st)[:, mask]
                        half_l1 = 0.5 * np.abs(sh - base_sh).sum(-1)[:, mask]
                        print(f"    {lbl:12s} dBA/seed={_fmt(dba.mean(1), 2)} (max|dBA|={np.abs(dba).max():.2f}) "
                              f"dStems/seed={_fmt(dst.mean(1), 1)} max_share_half_L1={half_l1.max():.3f}")
            missed = [t for t in arm["targets"] if not t["in_range"]]
            if missed:
                print("    missed targets:", [(t["target"], t["value"]) for t in missed])

    for rkey, mode in (("reserves_bins", "bins"), ("reserves_boxes", "boxes"), ("reserves_boxes_1m", "boxes"), ("reserves_boxes_03m", "boxes")):
        if rkey not in data:
            continue
        res = data[rkey]
        print(f"\n================ HULSMANN BUILD RESERVES: {rkey.upper()} ({res['runtime_s']}s) ================")
        plots = {(p["reserve"], p["plot"]): p for p in res["plots"]}
        keys = sorted(plots)
        o = np.array([[plots[k]["obs_stems"], plots[k]["obs_dq"], plots[k]["obs_ba"]] for k in keys])
        o = np.column_stack([o[:, :2], sdi(o[:, 0], o[:, 1]), o[:, 2]])
        err = lambda w, obs=o: np.median(np.abs(np.log(np.maximum(w, 1e-9) / obs)), 0)  # noqa: E731
        base_err = err(np.median(o, 0))
        print("  observed medians (stems, dq, sdi, ba):", _fmt(np.median(o, 0), 1),
              "naive baseline error:", _fmt(base_err, 3))
        by = {(row["depth"], row["rule"], row["seed"], row["reserve"], row["plot"]): row for row in res["rows"]}
        seeds = sorted({row["seed"] for row in res["rows"]})
        depths_present = [d for d in ("1.0m", "0.3m") if any(row["depth"] == d for row in res["rows"])]
        places = np.array([k[0] for k in keys])
        leads = np.array([plots[k]["lead"] for k in keys])

        for depth_label in depths_present:
            print(f"\n  --- {mode} @ {depth_label} ---")
            if mode == "boxes":
                sampled = {r: max(_sampled_slots(by[depth_label, r, s, *k]) for s in seeds for k in keys) for r in RULES}
                print("  sampled maximum slots:", sampled, "of 3072")
            ref_err = {}
            ref_w = {}
            for rule in RULES:
                ws = {}
                errs = []
                beech_ratios = []
                for s in seeds:
                    w = np.array([
                        [by[depth_label, rule, s, *k]["stems"],
                         by[depth_label, rule, s, *k]["dq"],
                         sdi(by[depth_label, rule, s, *k]["stems"], by[depth_label, rule, s, *k]["dq"]),
                         by[depth_label, rule, s, *k]["ba_total"]]
                        for k in keys
                    ])
                    ws[s] = w
                    errs.append(err(w))
                    br = [np.median((w[:, 3] / o[:, 3])[(places == pl) & (leads == "beech")])
                          for pl in sorted(set(places[leads == "beech"]))]
                    if br:
                        beech_ratios.append(round(float(np.median(br)), 3))
                if rule == "forclim":
                    ref_err = {s: errs[i] for i, s in enumerate(seeds)}
                    ref_w = ws
                print(f"  {rule:11s}: err 2.1={_fmt([e[0] for e in errs], 3)} "
                      f"2.2={_fmt([e[1] for e in errs], 3)} 2.6={_fmt([e[2] for e in errs], 3)} "
                      f"ba={_fmt([e[3] for e in errs], 3)} beech_ratio={beech_ratios}")
                if rule != "forclim":
                    de = np.array([errs[i] - ref_err[s] for i, s in enumerate(seeds)])
                    print(f"    paired dErr (vs forclim): 2.1={_fmt(de[:, 0], 4)} 2.2={_fmt(de[:, 1], 4)} "
                          f"2.6={_fmt(de[:, 2], 4)} ba={_fmt(de[:, 3], 4)}")
                    max_dba = max(float(np.abs(ws[s][:, 3] - ref_w[s][:, 3]).max()) for s in seeds)
                    print(f"    max |dBA| across {len(keys)} plots x {len(seeds)} seeds: {max_dba:.3f}")
            print("  Dry / highlighted plots (mean over seeds: aet/pet, BA, stems, lead share):")
            for k in keys:
                if k in LEAD or k[0] in ("Franzhorn", "Meinsberg", "Königsbuche"):
                    lead_t = plots[k]["lead"]
                    j = plots[k]["taxa"].index(lead_t)
                    cols = []
                    for rule in RULES:
                        rs_k = [by[depth_label, rule, s, *k] for s in seeds]
                        m_ba = float(np.mean([x["ba_total"] for x in rs_k]))
                        m_st = float(np.mean([x["stems"] for x in rs_k]))
                        m_sh = float(np.mean([x["ba_by_taxon"][j] / max(x["ba_total"], 1e-9) for x in rs_k]))
                        cols.append(f"{rule[:3]}={rs_k[0]['aet_pet_tm']:.3f} {m_ba:4.1f}/{m_st:3.0f}({m_sh:.0%})")
                    print(f"    {k[0]+' '+k[1]:18s} obs={plots[k]['obs_ba']:4.1f} | " + " | ".join(cols))


if __name__ == "__main__":
    os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "pilot":
        out = sys.argv[2] if len(sys.argv) > 2 else "/tmp/forclim_draw_pilot.json"
        grow(out, stage="all", pilot=True)
        tell(out)
    elif cmd == "grow":
        grow(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "all", pilot=False)
    elif cmd == "tell":
        tell(sys.argv[2])
    else:
        sys.exit("usage: pilot [OUT] | grow OUT [stage] | tell OUT")
