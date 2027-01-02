"""Building. Paired comparison of seedling background-death rules under count_once on Rannoch (dry and bog,
200 m and 500 m, with and without red deer, and after deer removal) and Mar Lodge (welch2019 building check).

Modes tested for Config.count_once:
  - none (True): current boxes behaviour (no background seedling death; only seedling_killed)
  - extra ("extra"): SEEDLING_DEATH * (1 - pace) + seedling_killed (0 at open pace = 1)
  - counted ("counted"): tested at commit 293510a and rejected (double-penalised pine hold pace and hill end)

Parts:
  A (spatial): 4 x 4 cells of 100 m (16 ha), 12 Highland native kinds, seed patches (4 pine, 2 birch, 1 rowan, 9 bare),
               200 yr, deer in {0, 5, 15, release(15 for 100 yr -> 0 for 100 yr)}, 4 grounds (200m/500m x dry/bog),
               young_end in {low, high}, seedling_end hill (+ lowland slice on 200m).
  B (open):    3 x 3 cells of 100 m (9 ha) bare ground, sparse outside seed (5% of counted crop for pine, birch, rowan),
               120 yr, deer in {0, 5, 15, release(15 for 60 yr -> 0 for 60 yr)}, 2 grounds (200m dry/bog),
               young_end in {low, high}, plus SEEDLING_DEATH sensitivity (0.05, 0.20) on 200m dry.
  C (mar):     Mar Lodge building check (lui dry 6.0 C 1000 mm, derry wet 5.5 C 1100 mm at 7 cm depth), 40 x 40 cells of
               25 m (100 ha), 30 yr (1985-2015), deer in {0, 10}, young_end in {low, high}, pine only.

Usage:
  uv run python experiments/rannoch_seedling_death.py run OUT.jsonl [workers] [parts]
  uv run python experiments/rannoch_seedling_death.py tell OUT.jsonl
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from queue import Queue

import jax.numpy as jnp
import numpy as np

KINDS_12 = ["pine", "birch", "rowan", "aspen", "willow", "alder", "oak", "hazel", "juniper", "holly", "ash", "elm"]
KINDS_3 = ["pine", "birch", "rowan"]
NEAR = {"pine": 4, "birch": 2, "rowan": 1}
MODES = {"none": True, "extra": "extra"}
STEP = 5
GRASS = 0.5
G50 = 42.0


def _gumbel_gusts(seed: int, years):
    spread = G50 / 10.9
    return np.array([G50 - 3.9 * spread + np.random.default_rng([seed, 34, int(y)]).gumbel(0.0, spread) for y in years])


def _bites(deer: float, look: dict, kinds: list[str], offer_kind_idx=None):
    """Coupled red-deer browsing share (rows, cols, classes, kinds), using weald.processes.browse (SCOTTISH, middle)."""
    from weald.processes import browse

    if deer <= 0:
        return np.zeros(look["ba"].shape, float)
    share = look["area"] / np.maximum(look["area"].sum(-1, keepdims=True), 1e-9)
    offer = browse.offer(look["stems"], look["dbh"], look["h"], look["halves"])
    of_cell = (offer * share[..., None]).sum(2)
    crowns = (look["cover"].sum(-1).clip(0, 1) * share).sum(-1)
    eaten = browse.taken(deer, of_cell.sum(-1), crowns, 0.0, GRASS, GRASS)
    b = browse.split(eaten, of_cell, [browse.SCOTTISH[k] for k in kinds])
    return np.broadcast_to(b[:, :, None], offer.shape).copy()


def _read_stand(run, state, raw, area, patch_m2, tall_mid):
    from weald.processes import rates
    from weald.run.runner import per_ha

    m = run.model
    h, n, q, _ = m._elements(state, m.live(run.params))
    h = np.asarray(h)
    n_ha = np.asarray(n) / patch_m2 * 1e4
    d = np.asarray(state["d"]) if "d" in state else np.asarray(rates.stem_dbh(jnp.asarray(h), q))
    T = len(run.lib.names)
    kind = np.asarray(state["tx"])[..., None, :] == np.arange(T)[:, None]
    stand = per_ha(raw[-1], area[-1])
    young = np.asarray(state["sdl"]) / patch_m2 * 1e4  # (ny, nx, C, T, S)
    return {
        "area": np.asarray(area[-1]),
        "stems_ha": stand[..., 0],
        "ba": stand[..., 1],
        "cover": stand[..., 4],
        "h": h[..., None, :],
        "dbh": d[..., None, :],
        "stems": n_ha[..., None, :] * kind,
        "young": young.sum(-1),
        "young_tall": young[..., 5:].sum(-1),  # >= 0.5 m
        "halves": (young * tall_mid).sum(-1) / 0.5,
        "occ": int((np.asarray(state["n"]) > 0).sum(-1).max()),
    }


def _make_ground(site: dict, M: int, cell_m: float, kinds: list[str], bog: str, seed_in_frac: float = 0.0, water_depth: float | None = None):
    from weald.ground.synthetic import SyntheticGround
    from weald.processes import browse, rates
    from weald.taxa.library import load

    g = SyntheticGround.sites([site] * M, patches=M, cell_m=cell_m)
    cls = 2 if bog == "thin" else 1
    lib = load("british15").subset(kinds)
    crop = rates.counted_crop(kinds, lib.arrays(("seed_m2",))["seed_m2"])
    S = len(rates.SEEDLING_EDGES) - 1
    ctx = {"seed": 1, "bitten": np.zeros((M, M, 1, len(kinds)), float)}

    def forcing(years):
        f = dict(g.forcing(years))
        f = {k: np.ascontiguousarray(np.asarray(v)[:, :, :, [cls]]) if np.ndim(v) >= 4 and np.shape(v)[3] == len(g.classes) else v
             for k, v in f.items()}
        sh = np.shape(f["t_cold"])
        gust = _gumbel_gusts(ctx["seed"], years)[:, None, None, None]
        b = np.broadcast_to(ctx["bitten"], (len(years),) + ctx["bitten"].shape).copy()
        small = np.repeat(b[..., None], S, -1)
        out = f | {
            "site_fraction": np.ones(sh + (1,)),
            "gust": np.broadcast_to(gust, sh + (1,)).copy(),
            "gust_50": np.full(sh + (1,), G50),
            "dams": np.full(sh, 16.0),
            "gyc_share": np.full(sh, 0.8),
            "browse_lost": b,
            "browsed": browse.KILL * b,
            "seedling_bitten": small,
            "seedling_killed": browse.KILL * small,
        }
        if seed_in_frac > 0:
            out["seed_in"] = np.broadcast_to(seed_in_frac * crop, sh + (len(kinds),)).copy()
        if bog == "thin":
            wd = 0.05 if water_depth is None else water_depth
            out["water_depth"] = np.full(sh + (1, 12), wd)
        return out

    ground = type("G", (), {
        "pet_form": g.pet_form, "grid": g.grid, "classes": (g.classes[cls],), "static": g.static,
        "forcing": staticmethod(forcing), "accept": staticmethod(lambda *a: None),
    })()
    return ground, lib, ctx


def run_spatial_group(ground_name: str, mode_name: str, young_end: str, seedling_end: str, seeds=(1, 2, 3), deer_list=("0", "5", "15", "release")):
    """Part A: 16 ha spatial Rannoch wood, compiled once across all deer schedules and seeds."""
    from weald.bench.common import make, recipe
    from weald.core.model import RAW
    from weald.processes import rates
    from weald.run.boxes import BOXES, REP, boxes

    sites = {
        "200m_dry": ({"t_mean": 7.0, "t_amp": 5.8, "precip": 1800.0}, "none"),
        "500m_dry": ({"t_mean": 5.2, "t_amp": 5.8, "precip": 2200.0}, "none"),
        "200m_bog": ({"t_mean": 7.0, "t_amp": 5.8, "precip": 1800.0, "wetness": 1.0, "soil_depth": 0.5}, "thin"),
        "500m_bog": ({"t_mean": 5.2, "t_amp": 5.8, "precip": 2200.0, "wetness": 1.0, "soil_depth": 0.5}, "thin"),
    }
    site, bog = sites[ground_name]
    M, cell_m = 4, 100.0
    patch_m2 = BOXES["patch_m2"]
    ground, lib, ctx = _make_ground(site, M, cell_m, KINDS_12, bog)
    changes = {"count_once": MODES[mode_name], "slots": 3072, "leaf_stem": "off"} | rates.old_oak(young_end, KINDS_12)  # oak and birch's leaf as the stored runs had it
    cfg, name = boxes(young_end=young_end, seedling_end=seedling_end, bog=bog, drought_slopes=ground.pet_form,
                      changes=changes, edges="wrapped", light_even=True, seed_rain=0.0, observe="stand", climate="fixed")
    run = make(recipe(REP), ground, lib=lib, chunk=STEP, **cfg)
    m = run.model
    live = m.live(run.params)
    tall_mid = (np.array(rates.SEEDLING_EDGES[:-1]) + np.array(rates.SEEDLING_EDGES[1:])) / 2
    order = np.random.default_rng(7).permutation(M * M)
    near = [k for k, n in NEAR.items() for _ in range(n)]
    cells = [near[i] if i < len(near) else None for i in order]
    reads = {50, 100, 110, 120, 130, 150, 200}

    def sched(dname, y):
        if dname == "release":
            return 15.0 if y < 100 else 0.0
        return float(dname)

    rows = []
    for dname in deer_list:
        for seed in seeds:
            t0 = time.time()
            ctx["seed"] = seed
            ctx["bitten"] = np.zeros((M, M, 1, len(KINDS_12)), float)
            st = run.init_state(0)
            for k in dict.fromkeys(c for c in cells if c):
                q = {a: jnp.asarray(np.asarray(b)[run.lib.names.index(k)]) for a, b in live.items()}
                h = float(min(18.0, 0.8 * float(q["h_max"])))
                cover = 0.1 if k == "rowan" else 1.0
                want = np.zeros(st["frac"].shape)
                for i, c in enumerate(cells):
                    if c == k:
                        want[i // M, i % M] = cover * patch_m2 / float(rates.crown_area(jnp.asarray(h), q))
                st, _ = run.plant(st, k, want * (np.asarray(st["frac"]) > 0), h, seed=seed, year=0)
            peak = 0
            rec_acc = np.zeros(len(KINDS_12), float)
            at = {}
            for y in range(0, 200, STEP):
                deer = sched(dname, y)
                if y == 0 and deer > 0:
                    # initialize browse on starting stand
                    pass
                st, raw, area = run.run(range(y, y + STEP), state=st, seed=seed)
                rec_acc += np.asarray(raw[..., RAW.index("recruits")]).sum(axis=(0, 1, 2, 3)) / (M * M)
                look = _read_stand(run, st, raw, area, patch_m2, tall_mid)
                peak = max(peak, look["occ"])
                b_next = _bites(sched(dname, y + STEP), look, list(run.lib.names))
                b_mean = ctx["bitten"].mean(axis=(0, 1, 2))
                ctx["bitten"] = b_next
                yr = y + STEP
                if yr in reads:
                    ba_k = look["ba"].mean(axis=(0, 1, 2))
                    st_k = look["stems_ha"].mean(axis=(0, 1, 2))
                    sdl_k = look["young"].mean(axis=(0, 1, 2))
                    sdlt_k = look["young_tall"].mean(axis=(0, 1, 2))
                    assert np.isfinite(ba_k).all()
                    at[yr] = {
                        "ba_ha": round(float(ba_k.sum()), 3),
                        "stems_ha": round(float(st_k.sum()), 1),
                        "sdl_ha": round(float(sdl_k.sum()), 1),
                        "sdl_tall_ha": round(float(sdlt_k.sum()), 1),
                        "rec_ha": round(float(rec_acc.sum()), 1),
                        "ba": {k: round(float(v), 3) for k, v in zip(run.lib.names, ba_k) if v > 0.005},
                        "stems": {k: round(float(v), 1) for k, v in zip(run.lib.names, st_k) if v > 0.5},
                        "sdl": {k: round(float(v), 1) for k, v in zip(run.lib.names, sdl_k) if v > 0.5},
                        "bitten": {k: round(float(b_mean[i]), 3) for i, k in enumerate(run.lib.names) if k in ("pine", "birch", "rowan")},
                    }
                    rec_acc[:] = 0.0
            assert peak < cfg["slots"], f"hit slot cap {peak}/{cfg['slots']}"
            rows.append({
                "part": "A", "ground": ground_name, "mode": mode_name, "young_end": young_end,
                "seedling_end": seedling_end, "deer": dname, "seed": seed, "name": name,
                "peak_slots": peak, "slots": cfg["slots"], "at": at, "seconds": round(time.time() - t0, 1),
            })
    return rows


def run_open_group(ground_name: str, mode_name: str, young_end: str, sd_death: float = 0.1, seeds=(1, 2, 3), deer_list=("0", "5", "15", "release")):
    """Part B: 9 ha bare Rannoch ground with sparse outside seed (5% of counted crop), isolating deer-held seedling store."""
    from weald.bench.common import make, recipe
    from weald.core.model import RAW
    from weald.processes import rates
    from weald.run.boxes import BOXES, REP, boxes

    sites = {
        "200m_dry": ({"t_mean": 7.0, "t_amp": 5.8, "precip": 1800.0}, "none"),
        "200m_bog": ({"t_mean": 7.0, "t_amp": 5.8, "precip": 1800.0, "wetness": 1.0, "soil_depth": 0.5}, "thin"),
    }
    site, bog = sites[ground_name]
    M, cell_m = 3, 100.0
    patch_m2 = BOXES["patch_m2"]
    old_death = rates.SEEDLING_DEATH
    rates.SEEDLING_DEATH = float(sd_death)
    try:
        ground, lib, ctx = _make_ground(site, M, cell_m, KINDS_3, bog, seed_in_frac=0.05)
        changes = {"count_once": MODES[mode_name], "slots": 3072, "leaf_crown": (), "drought_keep": ()}
        cfg, name = boxes(young_end=young_end, seedling_end="hill", bog=bog, drought_slopes=ground.pet_form,
                          changes=changes, edges="wrapped", light_even=True, seed_rain=0.0, observe="stand", climate="fixed")
        run = make(recipe(REP), ground, lib=lib, chunk=STEP, **cfg)
        tall_mid = (np.array(rates.SEEDLING_EDGES[:-1]) + np.array(rates.SEEDLING_EDGES[1:])) / 2
        reads = {60, 70, 80, 90, 100, 120}

        def sched(dname, y):
            if dname == "release":
                return 15.0 if y < 60 else 0.0
            return float(dname)

        rows = []
        for dname in deer_list:
            for seed in seeds:
                t0 = time.time()
                ctx["seed"] = seed
                ctx["bitten"] = np.zeros((M, M, 1, len(KINDS_3)), float)
                st = run.init_state(0)
                peak = 0
                rec_acc = np.zeros(len(KINDS_3), float)
                at = {}
                for y in range(0, 120, STEP):
                    st, raw, area = run.run(range(y, y + STEP), state=st, seed=seed)
                    rec_acc += np.asarray(raw[..., RAW.index("recruits")]).sum(axis=(0, 1, 2, 3)) / (M * M)
                    look = _read_stand(run, st, raw, area, patch_m2, tall_mid)
                    peak = max(peak, look["occ"])
                    b_mean = ctx["bitten"].mean(axis=(0, 1, 2))
                    ctx["bitten"] = _bites(sched(dname, y + STEP), look, list(run.lib.names))
                    yr = y + STEP
                    if yr in reads:
                        ba_k = look["ba"].mean(axis=(0, 1, 2))
                        st_k = look["stems_ha"].mean(axis=(0, 1, 2))
                        sdl_k = look["young"].mean(axis=(0, 1, 2))
                        sdlt_k = look["young_tall"].mean(axis=(0, 1, 2))
                        at[yr] = {
                            "ba_ha": round(float(ba_k.sum()), 3),
                            "stems_ha": round(float(st_k.sum()), 1),
                            "sdl_ha": round(float(sdl_k.sum()), 1),
                            "sdl_tall_ha": round(float(sdlt_k.sum()), 1),
                            "rec_ha": round(float(rec_acc.sum()), 1),
                            "ba": {k: round(float(v), 3) for k, v in zip(run.lib.names, ba_k)},
                            "stems": {k: round(float(v), 1) for k, v in zip(run.lib.names, st_k)},
                            "sdl": {k: round(float(v), 1) for k, v in zip(run.lib.names, sdl_k)},
                            "bitten": {k: round(float(b_mean[i]), 3) for i, k in enumerate(run.lib.names)},
                        }
                        rec_acc[:] = 0.0
                assert peak < cfg["slots"], f"hit slot cap {peak}/{cfg['slots']}"
                rows.append({
                    "part": "B", "ground": ground_name, "mode": mode_name, "young_end": young_end,
                    "sd_death": sd_death, "deer": dname, "seed": seed, "name": name,
                    "peak_slots": peak, "slots": cfg["slots"], "at": at, "seconds": round(time.time() - t0, 1),
                })
        return rows
    finally:
        rates.SEEDLING_DEATH = old_death


def run_mar_lodge_group(glen: str, mode_name: str, young_end: str, seeds=(1, 2, 3), deer_list=("0", "10")):
    """Part C: Mar Lodge building check (Welch & Scott 2019), 40x40 cells of 25 m, 30 yr."""
    from weald.bench.common import make, recipe
    from weald.processes import rates
    from weald.run.boxes import REP, boxes

    N, CELL = 40, 25.0
    patch_m2 = CELL ** 2
    if glen == "lui":
        site, bog, wd = {"t_mean": 6.0, "t_amp": 6.5, "precip": 1000.0}, "none", None
    else:
        site, bog, wd = {"t_mean": 5.5, "t_amp": 6.5, "precip": 1100.0, "wetness": 1.0}, "thin", 0.07
    ground, lib, ctx = _make_ground(site, N, CELL, ["pine"], bog, water_depth=wd)
    changes = {"count_once": MODES[mode_name], "leaf_crown": (), "drought_keep": (), "patch_m2": patch_m2, "slots": 512}
    cfg, name = boxes(young_end=young_end, seedling_end="hill", bog=bog, drought_slopes=ground.pet_form,
                      changes=changes, edges="wrapped", light_even=True, seed_rain=0.0, observe="stand", climate="fixed")
    run = make(recipe(REP), ground, lib=lib, chunk=3, **cfg)
    m = run.model
    p = m.live(run.params)
    tall_mid = (np.array(rates.SEEDLING_EDGES[:-1]) + np.array(rates.SEEDLING_EDGES[1:])) / 2
    yy, xx = np.mgrid[-2:3, -2:3]

    def standing(st, cone):
        h, n, _, _ = m._elements(st, p)
        h = np.asarray(h)
        n = np.broadcast_to(np.asarray(n), h.shape) * np.asarray(m.speaks(st["frac"]))[..., None]
        trees = ((h > 0) * n).sum((-1, -2)) - cone
        return (trees + np.asarray(st["sdl"]).sum((-1, -2, -3))) / patch_m2 * 1e4

    rows = []
    for dname in deer_list:
        deer = float(dname)
        for seed in seeds:
            t0 = time.time()
            ctx["seed"] = seed
            ctx["bitten"] = np.zeros((N, N, 1, 1), float)
            rng = np.random.default_rng(1000 + seed)
            cone = rng.random((N, N)) < 1 - np.exp(-0.28 * patch_m2 / 1e4)
            near = np.zeros((N, N), bool)
            for dy, dx in zip(yy.ravel(), xx.ravel()):
                if (dy * dy + dx * dx) * CELL ** 2 <= 50.0 ** 2:
                    near |= np.roll(np.roll(cone, dy, 0), dx, 1)
            st = run.init_state(0)
            st, _ = run.plant(st, "pine", cone.astype(float)[..., None] * (np.asarray(st["frac"]) > 0), 18.0, dbh=50.0, seed=seed, year=0)
            peak = 0
            for y in range(0, 27, 3):
                st, raw, area = run.run(range(y, y + 3), state=st, seed=seed)
                look = _read_stand(run, st, raw, area, patch_m2, tall_mid)
                peak = max(peak, look["occ"])
                ctx["bitten"] = _bites(deer, look, ["pine"])
            was = standing(st, cone)
            st, raw, area = run.run(range(27, 30), state=st, seed=seed)
            look = _read_stand(run, st, raw, area, patch_m2, tall_mid)
            peak = max(peak, look["occ"])
            young = np.minimum(was, standing(st, cone))
            plot = lambda dens: float((1 - np.exp(-dens * 60 / 1e4)).mean())  # noqa: E731
            assert peak < cfg["slots"], f"hit slot cap {peak}/{cfg['slots']}"
            rows.append({
                "part": "C", "glen": glen, "mode": mode_name, "young_end": young_end, "deer": dname,
                "seed": seed, "name": name, "peak_slots": peak, "slots": cfg["slots"],
                "pines_ha_near": round(float(young[near].mean()), 2),
                "pines_ha_beyond": round(float(young[~near].mean()), 2),
                "plots_with_pine_near": round(plot(young[near]), 4),
                "plots_with_pine_beyond": round(plot(young[~near]), 4),
                "sdl_ha_all": round(float(look["young"].mean()), 2),
                "ba_ha": round(float(look["ba"].mean()), 3),
                "seconds": round(time.time() - t0, 1),
            })
    return rows


def build_jobs(parts_sel: set[str]):
    modes = tuple(MODES)
    jobs = []
    if "A" in parts_sel:
        for g in ("200m_dry", "500m_dry", "200m_bog", "500m_bog"):
            for ye in ("low", "high"):
                for mode in modes:
                    jobs.append(("A", g, mode, ye, "hill"))
        for g in ("200m_dry", "200m_bog"):
            for mode in modes:
                jobs.append(("A_lowland", g, mode, "low", "lowland"))
    if "B" in parts_sel:
        for g in ("200m_dry", "200m_bog"):
            for ye in ("low", "high"):
                for mode in modes:
                    jobs.append(("B", g, mode, ye, "0.1"))
        for sd in ("0.05", "0.2"):
            jobs.append(("B_sens", "200m_dry", "extra", "low", sd))
    if "C" in parts_sel:
        for glen in ("lui", "derry"):
            for ye in ("low", "high"):
                for mode in modes:
                    jobs.append(("C", glen, mode, ye, ""))
    return jobs


def worker(args):
    kind = args[0]
    if kind == "A":
        rows = run_spatial_group(args[1], args[2], args[3], args[4])
    elif kind == "A_lowland":
        rows = run_spatial_group(args[1], args[2], args[3], args[4], deer_list=("0", "release"))
    elif kind == "B":
        rows = run_open_group(args[1], args[2], args[3], float(args[4]))
    elif kind == "B_sens":
        rows = run_open_group(args[1], args[2], args[3], float(args[4]), deer_list=("0", "15", "release"))
    elif kind == "C":
        rows = run_mar_lodge_group(args[1], args[2], args[3])
    else:
        raise ValueError(kind)
    for r in rows:
        print(json.dumps(r), flush=True)


def run_all(out_path: str, workers: int, parts_str: str):
    parts_sel = set(parts_str.split(","))
    jobs = build_jobs(parts_sel)
    env_base = os.environ | {"JAX_PLATFORMS": "cpu", "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}
    slots = Queue()
    for i in range(workers):
        slots.put(f"{2 * i},{2 * i + 1}")

    def go(job):
        cpus = slots.get()
        try:
            cmd = ["taskset", "-c", cpus, sys.executable, __file__, "one", *job]
            return job, subprocess.run(cmd, capture_output=True, text=True, env=env_base)
        finally:
            slots.put(cpus)

    t0 = time.time()
    failed = 0
    with ThreadPoolExecutor(workers) as ex, open(out_path, "w") as f:
        for job, res in ex.map(go, jobs):
            lines = [ln for ln in res.stdout.splitlines() if ln.startswith("{")]
            if res.returncode or not lines:
                failed += 1
                print("FAILED", job, res.stderr[-800:], file=sys.stderr, flush=True)
            for ln in lines:
                f.write(ln + "\n")
                f.flush()
    print(f"Done {len(jobs)} job groups ({failed} failed) in {time.time() - t0:.1f}s -> {out_path}", flush=True)
    if failed:
        sys.exit(1)


def tell(path: str):
    rows = [json.loads(ln) for ln in open(path)]
    # Part A summary
    pa = defaultdict(dict)
    for r in rows:
        if r["part"] == "A":
            pa[(r["ground"], r["seedling_end"], r["young_end"], r["deer"], r["mode"])][r["seed"]] = r

    def fmt_pair(base_d, alt_d, fn):
        ds = [fn(alt_d[s]) - fn(base_d[s]) for s in sorted(base_d) if s in alt_d]
        return f"[{min(ds):+.1f}..{max(ds):+.1f}]"

    print("=== PART A: Spatial 16 ha Rannoch wood (year 200; deer release at y100 -> y120 surge) ===")
    for (g, se, ye, d) in sorted({k[:4] for k in pa}):
        base = pa.get((g, se, ye, d, "none"), {})
        if not base:
            continue
        print(f"\n  {g}  sd={se}  young={ye}  deer={d}")
        for mode in ("none", "extra", "counted"):
            cur = pa.get((g, se, ye, d, mode), {})
            if not cur:
                continue
            ba200 = [cur[s]["at"]["200"]["ba_ha"] for s in sorted(cur)]
            st200 = [cur[s]["at"]["200"]["stems_ha"] for s in sorted(cur)]
            sdl100 = [cur[s]["at"]["100"]["sdl_ha"] for s in sorted(cur)]
            sdl200 = [cur[s]["at"]["200"]["sdl_ha"] for s in sorted(cur)]
            p_sh = [100 * cur[s]["at"]["200"]["ba"].get("pine", 0.0) / max(cur[s]["at"]["200"]["ba_ha"], 1e-9) for s in sorted(cur)]
            b_sh = [100 * cur[s]["at"]["200"]["ba"].get("birch", 0.0) / max(cur[s]["at"]["200"]["ba_ha"], 1e-9) for s in sorted(cur)]
            r_sh = [100 * cur[s]["at"]["200"]["ba"].get("rowan", 0.0) / max(cur[s]["at"]["200"]["ba_ha"], 1e-9) for s in sorted(cur)]
            d_ba = "" if mode == "none" else " dBA=" + fmt_pair(base, cur, lambda x: x["at"]["200"]["ba_ha"])
            d_st = "" if mode == "none" else " dSt=" + fmt_pair(base, cur, lambda x: x["at"]["200"]["stems_ha"])
            d_p = "" if mode == "none" else " dP%=" + fmt_pair(base, cur, lambda x: 100 * x["at"]["200"]["ba"].get("pine", 0.0) / max(x["at"]["200"]["ba_ha"], 1e-9))
            extra_rel = ""
            if d == "release":
                r120 = [cur[s]["at"]["120"]["rec_ha"] + cur[s]["at"]["110"]["rec_ha"] for s in sorted(cur)]
                st120 = [cur[s]["at"]["120"]["stems_ha"] for s in sorted(cur)]
                extra_rel = f" | post-rel(100-120): rec={np.mean(r120):.0f} st120={np.mean(st120):.0f}"
            print(f"    {mode:8s}: BA200={np.mean(ba200):5.1f}{d_ba:14s} st200={np.mean(st200):6.0f}{d_st:16s} "
                  f"P={np.mean(p_sh):4.1f}%{d_p:14s} B={np.mean(b_sh):4.1f}% R={np.mean(r_sh):4.1f}% "
                  f"sdl100={np.mean(sdl100):6.0f} sdl200={np.mean(sdl200):6.0f}{extra_rel}")

    pb = defaultdict(dict)
    for r in rows:
        if r["part"] == "B":
            pb[(r["ground"], r["young_end"], r["sd_death"], r["deer"], r["mode"])][r["seed"]] = r
    print("\n=== PART B: Open 9 ha Rannoch bare ground (5% seed; deer release at y60 -> y80/100/120) ===")
    for (g, ye, sdd, d) in sorted({k[:4] for k in pb}):
        base = pb.get((g, ye, 0.1, d, "none"), {})
        print(f"\n  {g}  young={ye}  sd_death={sdd}  deer={d}")
        for mode in ("none", "extra", "counted"):
            cur = pb.get((g, ye, sdd, d, mode), {})
            if not cur:
                continue
            sdl60 = [cur[s]["at"]["60"]["sdl_ha"] for s in sorted(cur)]
            st60 = [cur[s]["at"]["60"]["stems_ha"] for s in sorted(cur)]
            st80 = [cur[s]["at"]["80"]["stems_ha"] for s in sorted(cur)]
            ba80 = [cur[s]["at"]["80"]["ba_ha"] for s in sorted(cur)]
            ba120 = [cur[s]["at"]["120"]["ba_ha"] for s in sorted(cur)]
            st120 = [cur[s]["at"]["120"]["stems_ha"] for s in sorted(cur)]
            rec60_80 = [cur[s]["at"]["70"]["rec_ha"] + cur[s]["at"]["80"]["rec_ha"] for s in sorted(cur)]
            p120 = [100 * cur[s]["at"]["120"]["ba"].get("pine", 0.0) / max(cur[s]["at"]["120"]["ba_ha"], 1e-9) for s in sorted(cur)]
            b120 = [100 * cur[s]["at"]["120"]["ba"].get("birch", 0.0) / max(cur[s]["at"]["120"]["ba_ha"], 1e-9) for s in sorted(cur)]
            d_ba = "" if (mode == "none" or not base) else " dBA120=" + fmt_pair(base, cur, lambda x: x["at"]["120"]["ba_ha"])
            print(f"    {mode:8s}: y60(st={np.mean(st60):5.0f} sdl={np.mean(sdl60):6.0f}) "
                  f"y80(st={np.mean(st80):5.0f} BA={np.mean(ba80):4.1f} rec60-80={np.mean(rec60_80):5.0f}) "
                  f"y120(BA={np.mean(ba120):5.1f}{d_ba:16s} st={np.mean(st120):5.0f} P={np.mean(p120):4.1f}% B={np.mean(b120):4.1f}%)")

    pc = defaultdict(dict)
    for r in rows:
        if r["part"] == "C":
            pc[(r["glen"], r["young_end"], r["deer"], r["mode"])][r["seed"]] = r
    print("\n=== PART C: Mar Lodge building check (Welch & Scott 2019: near 600-2000/ha, plots 42-48%) ===")
    for (glen, ye, d) in sorted({k[:3] for k in pc}):
        print(f"  {glen:5s} young={ye:4s} deer={d:2s}:")
        for mode in ("none", "extra", "counted"):
            cur = pc.get((glen, ye, d, mode), {})
            if not cur:
                continue
            near = [cur[s]["pines_ha_near"] for s in sorted(cur)]
            bey = [cur[s]["pines_ha_beyond"] for s in sorted(cur)]
            pnear = [100 * cur[s]["plots_with_pine_near"] for s in sorted(cur)]
            pbey = [100 * cur[s]["plots_with_pine_beyond"] for s in sorted(cur)]
            print(f"    {mode:8s}: near={np.mean(near):6.1f}/ha ({np.mean(pnear):4.1f}% plots)  beyond={np.mean(bey):5.1f}/ha ({np.mean(pbey):4.1f}% plots)")


if __name__ == "__main__":
    if sys.argv[1] == "one":
        worker(sys.argv[2:])
    elif sys.argv[1] == "run":
        run_all(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 16, sys.argv[4] if len(sys.argv) > 4 else "A,B,C")
    elif sys.argv[1] == "tell":
        tell(sys.argv[2])
    else:
        raise SystemExit("usage: run OUT [workers] [parts] | one ... | tell OUT")
