"""Britain on wold's ground in weald's blocks, every year read, crowns back every N years: timed by part. Box, in /work/wold-open.
Arm json: years, N, block [by, bx], start (years BP of year 0), seed_rain (seed everywhere, so the timing has trees to step),
bounds [W, S, E, N] m for a window, seed (draws, default 0), whole_years (true: a frame's means are of every year of its periods, not of each period's last; sent turns it on), sent (true: each frame holds the seeds leaving each square in the mean year since the frame before, all kinds, to seed a finer run inside this one), store (folder of the national cut under WOLD_OUT, natural), checkpoint (path of the saved trees; the water's goes beside it), save_every (years, 1000), resume (true: go on from them), probe (print the first year's ground and stop), feed {frames, km, ca_min} to seed its sides from a finished run's frames, wrap (neighbour seed leaving west or east comes in at the other side), seed_file (an outer run's seed arriving, npz bp, taxa, cell_m, seed (P, ny, nx, T) seeds/m2/yr on this grid; each record holds until the next).
disperse (fft by default, summed in double within reach; shift is the exact sum), far ("logsech" | "exppow") with far_q {way or taxon: recruits per far seed} or low | middle | high (national.far_q_set) and founder (tree | seed), evaporation (warmth | sun, wold's aged), split (each habitat as that many equal stands), split_ground and sweet or sweet_plain (each stand sweet or sour by wold's sweet_share file, kept by a draw a square; sweet_food 3, sour_food 1), founders [kinds] (founders landed and stems by period, to founders.npz), inputs and run (wold peat files under WOLD_OUT), bare (squares they miss have no peat), rivers (false, or a path), drop [kinds], rep (bins | individuals), every (one square in each every x every, wold's). Prints its settings first.
Env WOLD_OUT: folder of natural, in-sea-open.npz, nation-sea.npz, rivers.npz."""
import functools
import json
import re, os, subprocess, sys, time
from dataclasses import replace
from pathlib import Path

import jax
import numpy as np

from wold.exchange import Dealt, MapGround, aged, load_manifest
from wold.history.grown import Grown
from wold.sources import Raw

from weald.bench.common import runner
from weald.run.national import National, far_q_set
from weald.taxa.library import load

arm = json.loads(sys.argv[1])
if "base" in arm:  # a file of choices (bench_box/arms/candidate.json); the arm adds its window and may not repeat a choice
    base = json.loads((Path(__file__).parent / arm["base"]).read_text())
    if set(base) & (set(arm) - {"base"}):
        raise SystemExit(f"the arm repeats choices its base holds: {sorted(set(base) & set(arm))}")
    arm = base | arm
_READ = set(re.findall(r"""arm(?:\.get\(|\[)["'](\w+)["']""", Path(__file__).read_text())) | {"base"}
if set(arm) - _READ:
    raise SystemExit(f"keys this driver does not read: {sorted(set(arm) - _READ)}")
O = Path(os.environ["WOLD_OUT"])
years, N, (by, bx), start = arm.get("years", 20), arm.get("N", 10), arm.get("block", [260, 220]), arm.get("start", 6000)
label = arm.get("label")
out = Path(os.environ.get("BENCH_OUT") or ("/work/weald/bench_box" if Path("/work/weald").exists() else "out/bench_box")) / label if label else None
if out is not None:
    out.mkdir(parents=True, exist_ok=True)
T = {}


def tick(part, t0):
    T[part] = T.get(part, 0.0) + time.perf_counter() - t0


t0 = time.perf_counter()
store = O / arm.get("store", "natural")
m = load_manifest(store, "open")
bounds = tuple(arm.get("bounds", m["bounds"]))
EV = {"every": arm["every"]} if arm.get("every", 1) != 1 else {}  # one square in each every x every worked, for them all (wold's MapGround)
g = MapGround(store, bounds, **EV)
if hasattr(g, "squares"):  # wold with every (palimpsest-sim's 672d54b)
    rows, cols = g.squares
    corner_at = rows - round((m["bounds"][3] - bounds[3]) / 1000), cols - round((bounds[0] - m["bounds"][0]) / 1000)
else:
    rows, cols = g.at[0] + g.grid.y0, g.at[1] + g.grid.x0
    corner_at = g.at
if arm.get("run"):  # `bare` gives a square the peat file lacks no peat and no sea, silently: name how many, and refuse a file grown on other squares
    with np.load(O / arm["run"]) as z_:
        has_ = {(int(a), int(b)) for a, b in z_["at"]}
    held_ = np.mean([(int(a), int(b)) in has_ for a, b in zip(rows, cols)])
    print(f"peat: {arm['run']} holds {held_:.1%} of the {len(rows)} squares worked", flush=True)
    if held_ < 0.9 and arm.get("run_covers") != "part":
        raise SystemExit("the peat file was not grown on these squares; name run_covers part if that is meant")
weather = Dealt(Raw.default(download=False), rows, cols, g.fields["dtr"], aged(store, bounds, corner_at, start, model=arm.get("air", "hadcm3"), **({"evaporation": arm["evaporation"]} if "evaporation" in arm else {})), years)
g = MapGround(store, bounds, N, weather, arm.get("water_steps", 4), Grown.read(O / arm.get("inputs", "in-before-open.npz"), O / arm.get("run", "nation-before-open.npz"), rows, cols, start, **({"bare": True} if arm.get("bare") else {})),
              rivers=(Path(arm["rivers"]) if isinstance(arm.get("rivers"), str) else O / "rivers.npz") if arm.get("rivers", True) else None, **EV, **({"sweet": O / arm["sweet"]} if "sweet" in arm else {}), **arm.get("mapground", {}))
if arm.get("fine"):  # the same window on the cells of a finer store: {"cells": store under WOLD_OUT, "foreshore": least fall of the sea floor from the land, m a metre, "storms": seed of the gusts, or null for none}
    from wold.finer import FineGround
    from wold.history.coast import coast as shore_of
    from wold.store import fetch
    if EV or arm.get("mapground", {}).get("storms") is not None:
        raise SystemExit("fine: every square is worked and the gusts are the cells' own (storms goes in fine, not mapground)")
    fine, cells = arm["fine"], O / arm["fine"]["cells"]
    if "storms" not in fine:
        raise SystemExit("fine: name storms, a seed or null: without it there are no gusts")
    m = load_manifest(cells, "open")
    fs = fetch(bounds, "open", cells).fields
    fat = np.nonzero((np.nan_to_num(fs["site_fraction[class]"])[..., [not c["treeless"] for c in m["classes"]]].sum(-1) > 0) & np.isfinite(fs["pr"]).all(-1))
    shore = shore_of(Raw.default(download=False), fs["land_fraction"], fs["elevation"], bounds, m["res"], fine.get("foreshore", 0.01))
    g = FineGround(g, cells, bounds, aged(cells, bounds, fat, start, model=arm.get("air", "hadcm3"), **({"evaporation": arm["evaporation"]} if "evaporation" in arm else {})), shore, storms=fine["storms"])
    print(f"fine: cells of {g.grid.cell_m:g} m; gusts: {'none' if fine['storms'] is None else 'seed ' + str(fine['storms'])}; bogs: {arm.get('run', 'nation-before-open.npz')}", flush=True)
km = float(g.grid.cell_m)  # square side, m
west, north = m["bounds"][0], m["bounds"][3]
if arm.get("probe"):  # the ground the trees would meet in the first year, then stop
    f = g.forcing(range(0, 1))
    fr, base = np.asarray(f["site_fraction"])[0], np.asarray(f["base_status"])
    base = base[0] if base.ndim == fr.ndim + 1 else base
    land = g.grid.land
    poor = (fr * (base <= 0.12)).sum(-1)[land]
    print(json.dumps(dict(probe=True, land=int(land.sum()), poor_share_of_land=round(float(poor.sum() / fr.sum(-1)[land].sum()), 3),
                          squares_half_poor=int((poor >= 0.5 * fr.sum(-1)[land]).sum()), base_min=round(float(base.min()), 3))), flush=True)
    if arm["probe"] != True:  # a path: keep the squares' poor share and the store's fields for scoring
        np.savez(arm["probe"], poor=(fr * (base <= 0.12)).sum(-1) / np.maximum(fr.sum(-1), 1e-9), land=land,
                 **{k: np.asarray(v) for k, v in g.fields.items() if np.ndim(v) == 2})
    sys.exit(0)
if arm.get("sway"):  # ground only, no trees: each class's share gained in all against its net change, per century and square
    land, cls, rows_ = g.grid.land, list(getattr(g, "classes", [])), []
    f0 = g.forcing(range(0, 1))
    print(json.dumps(dict(shape=list(np.shape(f0["site_fraction"])), keys=sorted(f0.keys()))), flush=True)
    prev = np.asarray(f0["site_fraction"])[0]
    first = prev.copy()
    gain = np.zeros(prev.shape); c0, out_ = prev.copy(), []
    for y0 in range(1, years, N):
        fr = np.asarray(g.forcing(range(y0, min(y0 + N, years)))["site_fraction"])
        for fy in fr:
            gain += np.maximum(fy - prev, 0.0); prev = fy
        if (y0 + N - 1) // 100 > (y0 - 1) // 100 or y0 + N >= years:
            net = np.abs(prev - c0); gross = gain
            sel = land[..., None] & (np.maximum(c0, prev) > 0)
            out_.append(dict(bp=start - (y0 + N - 1), gross_med=[round(float(np.median(gross[..., c][sel[..., c]])), 4) if sel[..., c].any() else 0 for c in range(gross.shape[-1])],
                             net_med=[round(float(np.median(net[..., c][sel[..., c]])), 4) if sel[..., c].any() else 0 for c in range(gross.shape[-1])],
                             gross_p99=[round(float(np.quantile(gross[..., c][sel[..., c]], 0.99)), 4) if sel[..., c].any() else 0 for c in range(gross.shape[-1])],
                             excess_p99=[round(float(np.quantile((gross[..., c] - net[..., c])[sel[..., c]], 0.99)), 4) if sel[..., c].any() else 0 for c in range(gross.shape[-1])],
                             excess_max=[round(float((gross[..., c] - net[..., c])[sel[..., c]].max()), 4) if sel[..., c].any() else 0 for c in range(gross.shape[-1])]))
            print(json.dumps(out_[-1]), flush=True)
            gain[:] = 0.0; c0 = prev.copy()
    print(json.dumps(dict(sway=True, first_to_last_max=float(np.abs(prev - first).max()), squares_changed=int((np.abs(prev - first).max(-1) > 1e-6).sum()), classes=[getattr(c, "name", str(c)) for c in cls])), flush=True)
    sys.exit(0)
edge_mask = edge_bp = None
if arm.get("edges"):
    from scipy.ndimage import distance_transform_edt
    e = json.loads(Path(arm["edges"]).read_text())
    land = g.grid.land
    coast = land & (distance_transform_edt(land) * km / 1000 <= arm.get("coast_km", 10))
    northing = north - (np.arange(g.grid.ny) + 0.5) * km - g.grid.y0 * km
    easting = west + (np.arange(g.grid.nx) + 0.5) * km + g.grid.x0 * km
    south = coast & (northing[:, None] < 200_000)
    east = coast & (easting[None, :] > 500_000) & (northing[:, None] < 390_000)
    edge_mask = np.stack([south, east], -1).astype("f4")
    when = dict(zip(e["taxa"], e["south_east_bp"]))
feed = None
if arm.get("feed"):  # sides fed from a finished run's frames: seed 1 (the coast's convention) within km of an occupied cell outside
    from scipy.ndimage import maximum_filter
    fd = arm["feed"]
    fdir, fkm, fmin = Path(fd["frames"]), fd.get("km", 5), fd.get("ca_min", 0.01)
    fmeta = np.load(fdir / "meta.npz")
    inside = np.zeros(fmeta["land"].shape, bool)
    inside[g.grid.y0 : g.grid.y0 + g.grid.ny, g.grid.x0 : g.grid.x0 + g.grid.nx] = True
    fbps = sorted(int(p.stem.split("_")[1]) for p in fdir.glob("frame_*.npz"))
    fcache = {}

    def feed(bp):
        f = min((b for b in fbps if b >= bp), default=fbps[-1])  # the last frame at or before this year
        if f not in fcache:
            fcache.clear()
            occ = (np.load(fdir / f"frame_{f:05d}.npz")["ca"].astype("f4") > fmin) & ~inside[..., None]
            fcache[f] = maximum_filter(occ, size=(2 * fkm + 1, 2 * fkm + 1, 1)).astype("f4")
        return fcache[f]
tick("wold build", t0)
work = g._year if hasattr(g, "_year") else None


def timed_year(*a, work=work):
    t = time.perf_counter()
    out = work(*a)
    tick("water (wold, whole country)", t)
    return out


g._year = timed_year


class Shared:
    """Fine cells for a run in blocks: the years are worked once for the whole window and cut for each block, and the crowns go back when every block has lived them."""

    def __init__(self, g):
        self._g, self._years, self._crowns = g, {}, {}

    def __getattr__(self, k):
        return getattr(self._g, k)

    def _back(self):
        for y, v in sorted(self._crowns.items()):
            self._g.accept(y, {"crown_cover": v})
        self._crowns = {}

    def forcing(self, years, part=(...,)):
        key = (years.start, years.stop)
        if key not in self._years:
            if self._crowns and years.start > max(self._crowns):
                self._back()
            self._years = {k: v for k, v in self._years.items() if k[1] > years.start} | {key: self._g.forcing(years)}
        return {k: v[(slice(None), *part)] if part != (...,) else v for k, v in self._years[key].items()}

    def accept(self, year, fields, part=(...,)):
        cc = np.asarray(fields["crown_cover"])
        self._crowns.setdefault(year, np.full((*self.grid.shape, cc.shape[-1]), np.nan, "f4"))[part] = cc

    def save(self, path, year):
        self._back()
        self._g.save(path, year)


if arm.get("fine"):
    g = Shared(g)


from weald.processes import rates  # noqa: E402
SPLIT = int(arm.get("split", 1))
# split_ground: stand j of a habitat's SPLIT is sweet (soil_food SWEET_FOOD) while (j + u)/SPLIT is under the class's sweet_share, else sour; u drawn once a square
SPLIT_GROUND = bool(arm.get("split_ground"))
SWEET_FOOD, SOUR_FOOD = arm.get("sweet_food", 3.0), arm.get("sour_food", 1.0)
SWEET_PLAIN = arm.get("sweet_plain")  # one sweet share for every dry class but bog, everywhere and always, in place of a file: a scan
if SPLIT_GROUND and not (("sweet" in arm or SWEET_PLAIN is not None) and (SPLIT > 1 or arm.get("fine"))):  # with one stand a fine cell is sweet or sour by lot, and a square's cells give its share
    raise SystemExit("split_ground needs a sweet file or sweet_plain, and split > 1 or fine cells")
U_SQ = np.random.default_rng([int(arm.get("seed", 0)), 5297]).random((g.grid.ny, g.grid.nx))
from weald.ground.contract import FIELDS as _CF  # noqa: E402
SPLIT_FIELDS = {k.split("[")[0] for k, v in _CF.items() if "class" in v[2]}


class Part:
    """One block's view of the national MapGround."""

    def __init__(self, g, b):
        self.g, self.part = g, (slice(b.y0, b.y0 + b.ny), slice(b.x0, b.x0 + b.nx))
        self.pet_form = "runs" if arm.get("evaporation", "warmth") == "warmth" else None  # the index the runs' slopes were fitted on (wold 3b83258)
        self.grid = replace(g.grid, ny=b.ny, nx=b.nx, y0=g.grid.y0 + b.y0, x0=g.grid.x0 + b.x0, land=g.grid.land[self.part])
        self.classes, self.seed_add, self.seed_near = tuple(c for c in g.classes for _ in range(SPLIT)), None, None
        self.add_fields = {}
        self.edge = None if edge_mask is None else edge_mask[self.part]

    def static(self):
        return {k: v[self.part] for k, v in self.g.static().items()}

    def forcing(self, years):
        t = time.perf_counter()
        f = self.g.forcing(years, self.part)
        T = len(lib.names)
        seed = np.zeros((len(years), self.grid.ny, self.grid.nx, T), "f4")
        if self.edge is not None:
            for i, y in enumerate(years):
                seed[i] += np.einsum("yxe,te->yxt", self.edge, (start - y <= edge_bp).astype("f4"))
        if self.seed_add is not None:
            seed += self.seed_add
        if self.seed_near is not None:
            f["seed_near"] = np.broadcast_to(self.seed_near, seed.shape).astype("f4")
        if feed is not None:
            for i, y in enumerate(years):
                seed[i] += feed(start - y)[self.grid.y0 : self.grid.y0 + self.grid.ny, self.grid.x0 : self.grid.x0 + self.grid.nx]
        if inflow is not None:
            for i, y in enumerate(years):
                seed[i] += inflow(start - y)[self.part]
        if rain_from is not None:  # seed everywhere, each taxon from its earlier continental edge date
            for i, y in enumerate(years):
                seed[i] += arm["rain_after_edge"] * (start - y <= rain_from).astype("f4")
        if self.edge is not None or self.seed_add is not None or rain_from is not None or feed is not None or inflow is not None:
            f["seed_in"] = seed
        if "deer" in arm:  # held deer per km2 of land, every cell and year; grass_round from National each period
            n = (len(years), self.grid.ny, self.grid.nx)
            f["deer"] = np.full(n, float(arm["deer"]), "f4")
            f |= {k: np.broadcast_to(v, n).astype("f4") for k, v in self.add_fields.items()}
        if SPLIT > 1:  # each habitat as SPLIT equal stands, cleared and grown apart, seeded from the same square
            for k in list(f):
                if k.split("[")[0] in SPLIT_FIELDS and np.ndim(f[k]) >= 4 and np.shape(f[k])[3] == len(self.g.classes):
                    f[k] = np.repeat(np.asarray(f[k]), SPLIT, axis=3) / (SPLIT if k == "site_fraction" else 1)
        if SWEET_PLAIN is not None:
            f["sweet_share"] = np.broadcast_to(np.array([0.0 if c.treeless or c.name == "bog" else float(SWEET_PLAIN) for c in self.g.classes], "f4"), (self.grid.ny, self.grid.nx, len(self.g.classes)))
        if "sweet_share" in f:
            ss = np.asarray(f.pop("sweet_share"))
            if SPLIT_GROUND:
                j = np.tile(np.arange(SPLIT), ss.shape[-1])
                sweet = (j + U_SQ[self.part][..., None]) / SPLIT < np.repeat(ss, SPLIT, axis=-1)
                base = np.asarray(f["base_status"])
                f["soil_food"] = np.where(base <= rates.VERY_POOR_BASE, 0.0, np.where(sweet, SWEET_FOOD, SOUR_FOOD)).astype("f4")  # bog peat: very poor
        tick("fields cut and handed (wold to weald)", t)
        self.food = np.asarray(f["soil_food"])[-1] if "soil_food" in f else None  # the last year's, for mix
        return f

    def accept(self, year, fields):
        t = time.perf_counter()
        cc = np.asarray(fields["crown_cover"])
        if SPLIT > 1:
            cc = cc.reshape(*cc.shape[:-1], -1, SPLIT).mean(-1)
        self.g.accept(year, {"crown_cover": cc}, self.part)
        tick("crowns handed back", t)


lib = load("british15").subset([k for k in ["birch", "pine", "hazel", "oak", "elm", "alder", "lime", "ash", "beech", "willow", "juniper", "aspen", "yew", "holly"] if k not in arm.get("drop", [])])
inflow = None
if arm.get("seed_file"):  # seed from an outer run: npz bp (P,), taxa (T,), cell_m, seed (P, ny, nx, T) seeds/m2/yr on this run's grid
    sf = np.load(arm["seed_file"])
    if float(sf["cell_m"]) != float(g.grid.cell_m) or sf["seed"].shape[1:3] != (g.grid.ny, g.grid.nx):
        sys.exit(f"seed_file grid {sf['seed'].shape[1:3]} at {float(sf['cell_m'])} m is not this run's {(g.grid.ny, g.grid.nx)} at {g.grid.cell_m} m")
    s_bp, s_tx = np.asarray(sf["bp"]), [str(t) for t in sf["taxa"]]
    s_seed = np.zeros(sf["seed"].shape[:3] + (len(lib.names),), "f4")
    for i, t in enumerate(lib.names):
        if t in s_tx:
            s_seed[..., i] = sf["seed"][..., s_tx.index(t)]

    def inflow(bp):  # the record at or before this year, none before the first
        j = np.searchsorted(-s_bp, -bp, side="right") - 1
        return s_seed[j] if j >= 0 else np.zeros_like(s_seed[0])
    s_far = None
    if "far" in sf.files:  # far seeds a year landing on each square from the outer run's trees: founders by far_q, drawn as the inner run's own
        s_far = np.zeros_like(s_seed)
        for i, t in enumerate(lib.names):
            if t in s_tx:
                s_far[..., i] = sf["far"][..., s_tx.index(t)]
print(f"entry_room {arm.get('model', {}).get('entry_room')}", flush=True)
if arm.get("model", {}).get("establishment") == "counted_young":  # every kind on the one ruler, or no run
    ym = dict(arm["model"].get("young_m2", []))
    for k in lib.names:
        print(f"young_m2 {k:8s} {ym[k]:g}" if k in ym else f"young_m2 {k:8s} ON ITS CROP", flush=True)
    if missing := [k for k in lib.names if k not in ym]:
        sys.exit(f"counted_young: no young_m2 for {missing}")
rain_from = None
if arm.get("rain_after_edge"):
    e = json.loads(Path(arm["rain_edges"]).read_text())
    w = dict(zip(e["taxa"], e["south_east_bp"]))
    rain_from = np.array([max(w.get(t, [-1e9, -1e9])) for t in lib.names], "f4")
if edge_mask is not None:
    edge_bp = np.array([when.get(t, [-1e9, -1e9]) for t in lib.names], "f4")  # (T, 2): south and east dates, years BP


FIRST = []
WEALD_HEAD = subprocess.run(["git", "-C", str(Path(__file__).resolve().parents[1]), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() or "unknown"


def make(b):
    rep = arm.get("rep", "bins")
    r = runner(rep, Part(g, b), lib=lib, dtype="float32", dispersal="two_dt", support_m=12000.0, disperse_method=arm.get("disperse", "fft"),
               seed_rain=arm.get("seed_rain", 1.0), chunk=N, **(({"n_bins": 10, "bin_move": "mean"} if rep == "bins" else {}) | {k: tuple(tuple(x) if isinstance(x, list) else x for x in v) if isinstance(v, list) else v for k, v in arm.get("model", {}).items()}))
    r.frames = not arm.get("whole_years", arm.get("sent", False))  # else a period's means are its last year alone
    if not FIRST:
        FIRST.append(r)
        c = r.cfg
        from weald.processes import rates as _rt
        if SPLIT_GROUND and c.soil_food not in ("esc", "measured"):
            raise SystemExit("split_ground hands soil_food, which the model reads only with soil_food esc or measured")
        if c.soil_food != "off":
            print("soil_food: NO ROW, never braked: " + (", ".join(_rt.soil_food_missing(list(lib.names), c.soil_food_lent)) or "none")
                  + "; LENT, a guess: " + (", ".join(f"{k} as {o}" for k, o in c.soil_food_lent) or "none"), flush=True)
        print(json.dumps({"settings": {k: getattr(c, k, None) for k in ("representation", "slots", "vigour_sd", "seeds_per_tree", "soil_food", "n_bins", "bin_move", "establishment", "est_light", "light_curve", "growth_budget",
              "mortality", "disturbance", "disturbance_interval", "reset_besides_wind", "ground_layer", "ground_kinds", "browse", "stress_p", "stress_p_sapling", "compact", "bird_carry", "nutcracker")}
              | {"disperse": arm.get("disperse", "fft"), "far": arm.get("far", False), "founder": arm.get("founder", "tree"), "wrap": arm.get("wrap", False), "air": arm.get("air", "hadcm3"), "edges": arm.get("edges"), "every": arm.get("every", 1),
                 "split": SPLIT, "split_ground": SPLIT_GROUND, "sweet": arm.get("sweet", SWEET_PLAIN),
                 "disp_m": dict(zip(lib.names, lib.value("disp_m").tolist())), "weald": WEALD_HEAD, "fitted": {k: getattr(_rt, k) for k in ("GB_SCALE", "GB_FALL", "GROWTH_DEATH_SCALE", "GROWTH_DEATH_SIZE")}}},
              default=str), flush=True)
    if arm.get("seed"):  # draws of every block keyed by this seed; 0 is wn_full's
        r.run = functools.partial(r.run, seed=int(arm["seed"]))
    return r


t = time.perf_counter()
NY, NX = g.grid.ny, g.grid.nx
nat = National(make, NY, NX, by, bx, g.grid.land, cell_m=float(g.grid.cell_m), far=arm.get("far", False), far_q={k: v for k, v in (far_q_set(arm["far_q"]) if isinstance(arm["far_q"], str) else arm["far_q"]).items() if k not in arm.get("drop", [])} if arm.get("far_q") else None, founder=arm.get("founder", "tree"), far_crop=arm.get("far_crop", "counted"), state_copy=arm.get("state_copy", "sync"), wrap_x=arm.get("wrap", False), ahead=arm.get("ahead", False))
nat.water = g if callable(getattr(g, "save", None)) and callable(getattr(g, "load", None)) else None  # the water's memory beside the trees'
if inflow is not None and s_far is not None:
    if not nat.far:
        sys.exit("seed_file holds far seed, and this run has none: name far")
    nat.far_outer = lambda y: s_far[j] if (j := np.searchsorted(-s_bp, -(start - y), side="right") - 1) >= 0 else np.zeros_like(s_far[0])
tick("weald build", t)
print(json.dumps({"far_q_used": dict(zip(nat.taxa, np.asarray(nat.q).tolist())) if nat.far else None, "far_crop": dict(zip(nat.taxa, np.round(nat.far_crop, 4).tolist())) if nat.far else None}), flush=True)
FT = [lib.names.index(k) for k in arm.get("founders", [])]  # far founders landed and stems standing, each period, for these kinds
FL = []
SENT = []  # each period's mean year of seed since the last frame


def on_frame(y, fr):
    if arm.get("sent"):
        SENT.append(nat.P_mean.astype(np.float32).copy())
    if out is not None and FT:
        FL.append((start - y, nat.far_n[..., FT].astype(np.float32), fr["stems"][..., FT].astype(np.float32), nat.P[..., FT].astype(np.float32)))
        if y % 1000 == 0 or y >= years:  # sent: seeds a year leaving each square, the far founders' source
            np.savez_compressed(out / "founders.npz", taxa=np.asarray(arm["founders"]), bp=np.array([a[0] for a in FL]), landed=np.stack([a[1] for a in FL]), stems=np.stack([a[2] for a in FL]), sent=np.stack([a[3] for a in FL]))
    if out is None or y % 100:
        return
    np.savez_compressed(out / f"frame_{start - y:05d}.npz", **({"sent": np.mean(SENT, 0)} if SENT else {}), ba=(fr["ba"] / (km * km / 1e4)).astype(np.float16), ca=(fr["ca"] / (km * km)).astype(np.float16),
                        hmax=fr["hmax"].astype(np.float16), **({"capped": (fr["capped"] / (km * km)).astype(np.float16)} if "capped" in fr else {}), **{k: fr[k].astype(np.float32) for k in ("stems", "lost", "lost_sp", "lit", "floor", "gap", "rec_open", "rec_under", "area_open", "area_under", "area_door") if k in fr}, bp=start - y)
    SENT.clear()
    full = nat.stands_full  # single trees: over 3 % after the first century and the run is not read
    print(json.dumps(dict(bp=start - y, s=round(time.perf_counter() - t0), **({"patches_full": round(full, 4)} if full is not None else {}),
                     **({"door": {t: round(float(fr["area_door"][..., i].sum() / max(float((fr["area_open"] + fr["area_under"]).sum()), 1e-9)), 4) for i, t in enumerate(nat.taxa) if t in arm.get("founders", ["elm"])}} if "area_door" in fr else {}), ca_km2={t: round(float(v)) for t, v in zip(nat.taxa, (fr["ca"] / 1e6).sum((0, 1)))})), flush=True)


ck = Path(arm["checkpoint"]) if arm.get("checkpoint") else None if out is None else out / "state.pkl"
y0 = 0
if arm.get("resume") and ck is not None and ck.exists():
    for b in nat.bl:  # weald's check of its settings reads year 0's ground, so it goes before trees and water are taken up
        b.runner._check_edits(b.runner.params)
    y0 = nat.load(ck)
if y0:
    print(f"taken up at year {y0}, trees and {'water' if nat.water is not None else 'no water memory'}", flush=True)
if out is not None:
    np.savez(out / "meta.npz", taxa=np.asarray(lib.names), land=g.grid.land, west=west + g.grid.x0 * km, north=north - g.grid.y0 * km, start=start, cell_m=km, ca_unit="cover")
nat.run(range(y0, years), N, on_frame, checkpoint=ck, every=arm.get("save_every", 1000))
if arm.get("mix"):  # per stand at the end: basal area by kind (ny, nx, C, T), the stand's share of the cell, its class and soil food
    import jax.numpy as jnp
    from weald.processes import rates as _r
    from weald.run.national import unpack as _unpack
    BA, FR, FOOD = np.zeros((NY, NX, len(nat.bl[0].runner.classes), len(lib.names)), "f4"), np.zeros((NY, NX, len(nat.bl[0].runner.classes)), "f4"), np.full((NY, NX, len(nat.bl[0].runner.classes)), np.nan, "f4")
    for b in nat.bl:
        r_ = b.runner
        with jax.enable_x64(r_.cfg.dtype != "float32"):
            st_ = {k: jnp.asarray(v) for k, v in _unpack(nat._packed(b.state)).items() if hasattr(v, "shape")}
            h_, n_, pe_, _ = r_.model._elements(st_, r_.model.live(r_.params))
            ba_ = np.asarray(r_.model._per_taxon(st_, n_ * _r.basal_area(h_, pe_)))
        sl_ = (slice(b.y0, b.y0 + b.ny), slice(b.x0, b.x0 + b.nx))
        spk_ = np.asarray(r_.model.speaks(st_["frac"]))  # a stand's sums for the ground it stands for
        BA[sl_] = ba_ * spk_[..., None]
        FR[sl_] = np.asarray(st_["frac"])
        if getattr(r_.ground, "food", None) is not None:
            FOOD[sl_] = np.broadcast_to(r_.ground.food, FR[sl_].shape)
    np.savez(arm["mix"], ba=BA, frac=FR, food=FOOD, land=g.grid.land, classes=np.asarray([c.name for c in nat.bl[0].runner.classes]),
             treeless=np.asarray([bool(c.treeless) for c in nat.bl[0].runner.classes]), taxa=np.asarray(lib.names), cell_m=km, year=years, start=start)
    print(f"mix: {arm['mix']}", flush=True)
# One clock: building, then weald's parts, whose "not clocked" fills them up to the whole of its run. The rest of T is told as inside: those seconds are in weald's parts already.
water = T.pop("water (wold, whole country)", 0.0)
inside = {"ground forcing: water": water, "ground forcing: fields cut and handed": T.pop("fields cut and handed (wold to weald)", 0.0) - water, "steps: crowns handed back": T.pop("crowns handed back", 0.0)}
parts = {k: round(v, 1) for k, v in (T | {f"weald: {k}": v for k, v in nat.timing.items()}).items()}
print(json.dumps(dict(arm=arm, grid=[NY, NX], land=int(g.grid.land.sum()), blocks=len(nat.bl), s_per_yr={k: round(v / years, 3) for k, v in parts.items()},
                      totals=parts, whole=round(time.perf_counter() - t0, 1), inside={k: round(v, 1) for k, v in inside.items()}, beside={k: round(v, 1) for k, v in nat.beside.items()}, gpu_peak_gb=round((jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0) / 1e9, 2))), flush=True)
