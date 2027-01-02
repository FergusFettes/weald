"""Building. Paired Lake District or Breckland 10 km box comparison on wold's release (warmth/runs) vs integration (sun/FAO-56) ground (issue #37).

uv run --with 'git+https://github.com/FergusFettes/wold.git' python experiments/lake_district_sun.py \
    --wold-data ~/data/wold --out summary.jsonl --years 200 --seeds 1,2,3 --bog thin --young low --slots 3072

For the dry lowland run use --site breckland (see breckland_sun.md). The defaults below describe the Lakes.
Uses wold's precomputed national store (natural/), river lines (rivers/), and out/in.npz (k_pet for warmth/release,
k_sun for HadUK-Grid FAO-56 Penman-Monteith/integration) on the open 10 km Lake District building box
(327000..337000 E, 507000..517000 N; right-sized.md). Detrended 1971-2010 TerraClimate anomalies at the box centre
(54.50 N, -3.05 E) are dealt in 4-year runs (wold.engine.weather.draw) and laid onto both profiles identically per
seed, with paired storm gusts (storms=seed). Zero people, zero deer, zero observations read; labelled building.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
import urllib.request
from pathlib import Path

import numpy as np

from weald.bench.common import make, recipe, taxa
from weald.processes import rates
from weald.run.boxes import BOXES, REP, boxes
from weald.run.runner import per_ha

BOUNDS = (327000, 507000, 337000, 517000)  # Lake District open 10 km box (right-sized.md)
# wold fine_cuts.BOXES, centres converted from British National Grid to WGS84.
SITES = {"lakes": (BOUNDS, (54.50, -3.05)), "breckland": ((582000, 278000, 592000, 288000), (52.413, 0.748))}
RECORD = (1971, 2010)
BLOCK = 5
PATCH = BOXES["patch_m2"]
EXT_SEED_SHARE = 0.05  # external trickle as share of counted_crop so bare ground colonises cleanly
TERRACLIMATE = "http://thredds.northwestknowledge.net:8080/thredds/dodsC/agg_terraclimate_{}_1950_CurrentYear_GLOBE.nc"
TC_VARS = ("tmax", "tmin", "ppt", "pet")
WORRELL_ZONE = 16.0  # Worrell 1987 northern England uplands (350 m, topex 30)


def fetch_centre_swings(cache: Path, centre) -> dict[str, np.ndarray]:
    """Detrended 1971-2010 monthly swings from TerraClimate at the chosen box centre."""
    from wold.engine.weather import _trend

    cache.parent.mkdir(parents=True, exist_ok=True)
    if not cache.exists():
        def ask(var, what, kind="ascii"):
            url = f"{TERRACLIMATE.format(var)}.{kind}" + (f"?{what}" if what else "")
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "weald"}), timeout=120) as r:
                return r.read().decode("utf-8")

        def axis(name):
            return np.array(ask("ppt", name).split(f"{name}[")[-1].split("\n", 1)[1].replace("\n", " ").split(","), float)

        lats, lons, n = axis("lat"), axis("lon"), len(axis("time"))
        n -= n % 12
        i0, j0 = int(np.abs(lats - centre[0]).argmin()), int(np.abs(lons - centre[1]).argmin())
        cols = {}
        for v in TC_VARS:
            das = ask(v, "", "das").split(f"    {v} {{")[1].split("}")[0]
            sc, off, fill = (float(re.search(rf"\b{k} (\S+);", das).group(1)) for k in ("scale_factor", "add_offset", "_FillValue"))
            txt = ask(v, f"{v}.{v}[0:1:{n - 1}][{i0}:1:{i0}][{j0}:1:{j0}]")
            arr = np.array([float(x) for x in re.findall(r"^\[\d+\]\[0\], (\S+)$", txt, re.M)])
            cols[v] = np.where(arr == fill, np.nan, arr * sc + off)
        with cache.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["year", "month", *TC_VARS])
            for k in range(n):
                w.writerow([1950 + k // 12, k % 12 + 1, *[f"{cols[v][k]:.2f}" for v in TC_VARS]])

    a = np.genfromtxt(cache, delimiter=",", names=True)
    years = a["year"].reshape(-1, 12)[:, 0].astype(int)
    on = (years >= RECORD[0]) & (years <= RECORD[1])
    tas = ((a["tmax"] + a["tmin"]) / 2).reshape(-1, 12)[on]
    pr = a["ppt"].reshape(-1, 12)[on]
    pet = a["pet"].reshape(-1, 12)[on]
    # Exact detrended anomaly form of wold.exchange.Dealt (40, 12)
    dt = tas - _trend(tas[:, None, :])[:, 0, :]
    r_pr = pr / np.maximum(_trend(pr[:, None, :])[:, 0, :], 1e-3)
    r_pet = pet / np.maximum(_trend(pet[:, None, :])[:, 0, :], 1e-3)
    return {"tas": dt, "pr": r_pr / r_pr.mean(0), "pet": r_pet / r_pet.mean(0)}


def load_box_climate(wold_data: Path, squares: tuple[np.ndarray, np.ndarray]) -> dict[str, np.ndarray]:
    """Read wold's precomputed k_tas, k_pr, k_pet (warmth) and k_sun (HadUK-Grid FAO-56 PM) for these national squares."""
    in_npz = next(p for p in (wold_data / "out" / "in.npz", wold_data / "in.npz") if p.exists())
    with np.load(in_npz) as z:
        at = z["at"]
        lut = {(int(r), int(c)): i for i, (r, c) in enumerate(at)}
        idx = np.array([lut[(int(r), int(c))] for r, c in zip(squares[0], squares[1], strict=True)])
        return {k: z[k][idx].astype(float) for k in ("k_tas", "k_pr", "k_pet", "k_sun")}


class ProfileWeather:
    """Weather callable for wold.MapGround laying dealt 1971-2010 anomalies onto release (warmth) or integration (sun) means."""

    def __init__(self, base: dict[str, np.ndarray], swings: dict[str, np.ndarray], years: int, seed: int, evaporation: str):
        from wold.engine.weather import RUN_OF_YEARS, draw

        self.base = base
        self.swings = swings
        self.evaporation = evaporation
        self.drawn = draw(seed, len(swings["tas"]), years, RUN_OF_YEARS)

    def __call__(self, year: int, rows, columns) -> dict[str, np.ndarray]:
        k = int(self.drawn[year % len(self.drawn)])
        return {
            "tas": self.base["tas"] + self.swings["tas"][k],
            "pr": self.base["pr"] * self.swings["pr"][k],
            "pet": self.base["pet"] * self.swings["pet"][k],
        }


# Weather label, national PET field and drought-line slopes for each arm.
PROFILES = {"sun_only": ("sun", "k_sun", "sun"), "release": ("warmth", "k_pet", "runs"), "integration": ("sun", "k_sun", "sun")}


class BoxGround:
    """Wraps wold.MapGround with terrain-derived DAMS, Worrell gyc_share, external seed trickle, and checked evaporation."""

    def __init__(self, mg, crop: np.ndarray, elev: np.ndarray, aspect: np.ndarray):
        self.mg = mg
        self.grid, self.classes, self.static, self.accept = mg.grid, mg.classes, mg.static, mg.accept
        self.pet_form = mg.pet_form
        expected = {"warmth": "runs", "sun": "sun"}.get(getattr(mg.weather, "evaporation", None))
        if expected is None or self.pet_form != expected:
            raise ValueError(f"MapGround pet_form={mg.pet_form!r} disagrees with weather requiring {expected!r}")
        # Terrain-based upland exposure gradient (esc_rannoch.py DAMS gradient + Worrell 1987 stature share)
        self.dams = 16.0 + (elev - 400.0) / 100.0
        asp = np.where(np.isfinite(aspect), aspect, 0.0)
        self.gyc_share = rates.worrell_share(elev, 30.0, asp, 0.0, WORRELL_ZONE)
        self.seed_in = (EXT_SEED_SHARE * crop).astype(float)
        self.last_diag = {}

    def forcing(self, years: range) -> dict:
        f = dict(self.mg.forcing(years))
        sh = np.shape(f["t_cold"])
        self.last_diag = {
            "pet_yr": f["pet"].sum(-1).mean(0),
            "water_depth": f["water_depth"].mean((0, -1)),
            "wetness": f["wetness"].mean(0),
            "moisture": f["moisture"].mean(0),
            "aet_pet_tm": f["aet_pet_tm"],
        }
        return f | {
            "dams": np.broadcast_to(self.dams, sh).copy(),
            "gyc_share": np.broadcast_to(self.gyc_share, sh).copy(),
            "seed_in": np.broadcast_to(self.seed_in, sh + (len(self.seed_in),)).copy(),
        }


def summarise_state(run, state, raw, area, bog_mask: np.ndarray, year: int) -> dict:
    """Per-ha stems, trunk area (m2/ha), and each kind's share on bog, off bog, and whole box."""
    names = list(run.lib.names)
    stand = per_ha(raw[-1], area[-1])  # (ny, nx, C, T, 7): stems, ba, h_mean, hmax, ca, rec, deaths
    stems_ha = stand[..., 0]  # (ny, nx, C, T)
    ba_ha = stand[..., 1]     # (ny, nx, C, T)
    cover = stand[..., 4].sum(-1).clip(0.0, 1.0)  # (ny, nx, C)
    young_ha = np.asarray(state["sdl"]).sum((-1, -2)) / PATCH * 1e4  # (ny, nx, C)

    # Big stems (>= 10 cm dbh)
    h, n, q, _ = run.model._elements(state, run.model.live(run.params))
    n_ha = np.asarray(n) / PATCH * 1e4
    d = np.asarray(rates.stem_dbh(h, q))
    big_ha = (n_ha * (d >= 10.0)).sum(-1)  # (ny, nx, C)

    land_cls = np.array([not c.treeless for c in run.classes])
    a = np.asarray(area[-1]) * land_cls  # (ny, nx, C)
    masks = {
        "all": np.ones_like(bog_mask, bool),
        "bog": bog_mask,
        "off_bog": ~bog_mask,
    }
    out = {"year": year, "peak_slots": int((np.asarray(state["n"]) > 0).sum(-1).max())}
    for key, m in masks.items():
        w = a * m
        tot_a = float(w.sum())
        if tot_a <= 0:
            out[key] = {"area_ha": 0.0}
            continue
        ba_by = (ba_ha * w[..., None]).sum((0, 1, 2)) / tot_a
        stems_by = (stems_ha * w[..., None]).sum((0, 1, 2)) / tot_a
        tot_ba = float(ba_by.sum())
        tot_stems = float(stems_by.sum())
        shares = {k: round(float(100.0 * v / tot_ba), 2) if tot_ba > 1e-9 else 0.0 for k, v in zip(names, ba_by, strict=True)}
        out[key] = {
            "area_ha": round(tot_a / 1e4, 1),
            "stems_ha": round(tot_stems, 1),
            "big_stems_ha": round(float((big_ha * w).sum() / tot_a), 1),
            "young_ha": round(float((young_ha * w).sum() / tot_a), 1),
            "ba_m2ha": round(tot_ba, 3),
            "cover_pct": round(float(100.0 * (cover * w).sum() / tot_a), 1),
            "share_pct": shares,
            "stems_by_kind": {k: round(float(v), 1) for k, v in zip(names, stems_by, strict=True)},
            "ba_by_kind": {k: round(float(v), 3) for k, v in zip(names, ba_by, strict=True)},
        }
    return out


def river_lines(data: Path, grow_peat: bool) -> Path | None:
    """Use the lines recorded in lake_peat.yaml. Only the earlier mapped run allowed dry shores."""
    folder = data / "rivers"
    recorded = folder / "britain-recorded-3f8ee24f.npz"
    if recorded.is_file():
        return recorded
    if grow_peat or any(folder.glob("*.npz")):
        raise FileNotFoundError(f"expected Lake District river lines at {recorded}")
    return None


def build_map_ground(wold_data: Path, profile: str, swings: dict[str, np.ndarray], years: int, seed: int, grown=None, *, bounds=BOUNDS):
    import wold

    store = str(wold_data / "natural")
    rivers = river_lines(wold_data, grown is not None)
    probe = wold.MapGround(store, bounds, rivers=rivers, block=BLOCK)
    clim = load_box_climate(wold_data, probe.squares)
    evap_name, field, _ = PROFILES[profile]
    base = {"tas": clim["k_tas"], "pr": clim["k_pr"], "pet": clim[field]}
    weather = ProfileWeather(base, swings, years + BLOCK, seed, evaporation=evap_name)
    double = False
    if grown is not None:
        from lake_peat import settings

        double = settings(profile).double_slope
    mg = wold.MapGround(store, bounds, rivers=rivers, block=BLOCK, weather=weather, storms=seed, grown=grown, double_slope=double)
    tile = wold.store.fetch(bounds, "open", store)
    elev = np.nan_to_num(tile.fields["elevation"].astype(float))
    aspect = tile.fields["aspect"].astype(float)
    bog_mask = np.zeros(mg.grid.shape + (len(mg.classes),), bool)
    if grown is None:
        bog_mask[mg.at] = mg.mapped_bog
    else:
        if not mg.parted or mg.classes[-1].name != "bog":
            raise ValueError("expected a separate bog class")
        if mg.mire.double_slope != double:
            raise ValueError("mire drainage disagrees with profile")
        bog_mask[..., -1] = True
    return mg, elev, aspect, bog_mask, rivers


def run_one(wold_data: Path, swings: dict[str, np.ndarray], profile: str, bog: str, young_end: str, seed: int, years: int, read_at: list[int], slots: int = 1536, grown=None, *, site="lakes") -> dict:
    t0 = time.time()
    lib = taxa()  # all 15 native kinds in british15
    kinds = list(lib.names)
    crop = np.asarray(rates.counted_crop(kinds, lib.arrays(("seed_m2",))["seed_m2"]), float)
    mg, elev, aspect, bog_mask, rivers = build_map_ground(wold_data, profile, swings, years, seed, grown, bounds=SITES[site][0])
    pet_form = PROFILES[profile][2]
    raw_wold_pet_form = mg.pet_form

    ground = BoxGround(mg, crop, elev, aspect)
    changes = ({"slots": slots} if slots != BOXES["slots"] else {}) | {"leaf_stem": "off"} | rates.old_oak(young_end, kinds)  # oak and birch's leaf as the stored runs had it
    cfg, name = boxes(
        young_end=young_end,
        seedling_end="hill",
        bog=bog,
        drought_slopes=pet_form,
        changes=changes,
        edges="wrapped",
        light_even=True,
        seed_rain=0.0,
        observe="stand",
    )
    run = make(recipe(REP), ground, lib=lib, chunk=BLOCK, **cfg)
    state = run.init_state(0)
    peak_slots = 0
    diag_acc = {"pet_yr": [], "water_depth": [], "wetness": [], "moisture": [], "aet_pet_tm": []}
    snapshots = {}
    yr = 0
    for target in read_at:
        while yr < target:
            step_to = min(yr + BLOCK, target)
            state, raw, area = run.run(range(yr, step_to), state=state, seed=seed)
            peak_slots = max(peak_slots, int((np.asarray(state["n"]) > 0).sum(-1).max()))
            for k in diag_acc:
                diag_acc[k].append(ground.last_diag[k])
            yr = step_to
        snapshots[target] = summarise_state(run, state, raw, area, bog_mask, target)
        assert np.isfinite(snapshots[target]["all"]["ba_m2ha"]), "non-finite BA"
        if peak_slots >= cfg["slots"]:
            print(f"WARNING: hit slot ceiling ({peak_slots}/{cfg['slots']}) at year {target}", flush=True)

    # Ground forcing summary across run (on bog vs off bog)
    land_cls = np.array([not c.treeless for c in run.classes])
    a0 = np.asarray(area[-1]) * land_cls
    wd = np.mean(diag_acc["water_depth"], axis=0)
    wet = np.mean(diag_acc["wetness"], axis=0)
    # Apply the hard line to annual indices before averaging. Ground area is
    # fixed through the tree years. This counts land-years, including bare land.
    annual = np.concatenate(diag_acc["aet_pet_tm"])
    ap = annual.mean(0)
    beech = float(run.params["dl_b"][kinds.index("beech")])
    stopped = (beech * (1 - annual) >= 1).mean(0)
    pet_yr = float(np.mean(diag_acc["pet_yr"]))
    g_diag = {"pet_mm_yr": round(pet_yr, 1), "min_aet_pet_block": round(float(min(a.mean(0).min() for a in diag_acc["aet_pet_tm"])), 4)}
    for key, m in (("bog", bog_mask), ("off_bog", ~bog_mask)):
        w = a0 * m
        tw = float(w.sum())
        if not tw:
            g_diag[key] = None
            continue
        active = w > 0
        g_diag[key] = {
            "water_depth_m": round(float((wd * w).sum() / tw), 3),
            "water_depth_med_m": round(float(np.median(wd[active])), 3),
            "shallow_pct": round(float(100.0 * (w * (wd <= 0.3)).sum() / tw), 2),
            "wetness": round(float((wet * w).sum() / tw), 3),
            "beech_zero_pct": round(float(100 * (stopped * w).sum() / tw), 3),
            "aet_pet_tm": round(float((ap * w).sum() / tw), 4),
        }

    return {
        "site": site,
        "profile": profile,
        "river_file": rivers.name if rivers else None,
        "grown_bog": grown is not None,
        "double_slope": bool(grown is not None and mg.mire.double_slope),
        "pet_form": pet_form,
        "wold_mapground_pet_form": raw_wold_pet_form,
        "bog": bog,
        "young_end": young_end,
        "seed": seed,
        "years": years,
        "name": name,
        "peak_slots": peak_slots,
        "slots": cfg["slots"],
        "hit_slot_cap": peak_slots >= cfg["slots"],
        "ground_diag": g_diag,
        "at": snapshots,
        "seconds": round(time.time() - t0, 1),
    }


def check_refusals(wold_data: Path, swings: dict[str, np.ndarray], bounds):
    """Confirm issue #37 guardrails: crossed names raise after wrapping each ground."""
    lib = taxa()
    kinds = list(lib.names)
    crop = np.asarray(rates.counted_crop(kinds, lib.arrays(("seed_m2",))["seed_m2"]), float)
    mg_sun, elev, aspect, _, _ = build_map_ground(wold_data, "integration", swings, 10, 1, bounds=bounds)
    mg_rel, _, _, _, _ = build_map_ground(wold_data, "release", swings, 10, 1, bounds=bounds)
    print(f"guardrail check: release MapGround.pet_form={mg_rel.pet_form!r}, integration MapGround.pet_form={mg_sun.pet_form!r}", flush=True)
    # Crossing sun ground with runs slopes must raise
    g_sun = BoxGround(mg_sun, crop, elev, aspect)
    cfg_runs, _ = boxes(young_end="low", seedling_end="hill", bog="thin", drought_slopes="runs", edges="wrapped", light_even=True, seed_rain=0.0, observe="stand")
    try:
        make(recipe(REP), g_sun, lib=lib, chunk=BLOCK, **cfg_runs)
    except ValueError as e:
        assert "never crossed" in str(e), e
        print(f"guardrail ok (sun ground + runs slopes refused): {e}", flush=True)
    else:
        raise AssertionError("expected ValueError for sun ground + runs slopes")
    # Crossing release ground with sun slopes must raise
    g_rel = BoxGround(mg_rel, crop, elev, aspect)
    cfg_sun, _ = boxes(young_end="low", seedling_end="hill", bog="thin", drought_slopes="sun", edges="wrapped", light_even=True, seed_rain=0.0, observe="stand")
    try:
        make(recipe(REP), g_rel, lib=lib, chunk=BLOCK, **cfg_sun)
    except ValueError as e:
        assert "never crossed" in str(e), e
        print(f"guardrail ok (runs ground + sun slopes refused): {e}", flush=True)
    else:
        raise AssertionError("expected ValueError for runs ground + sun slopes")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wold-data", type=Path, required=True)
    ap.add_argument("--grow-peat", action="store_true", help="grow bog in fifths on undug ground before the trees")
    ap.add_argument("--site", choices=SITES, default="lakes")
    ap.add_argument("--cache", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--years", type=int, default=200)
    ap.add_argument("--read", default="50,100,200")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--bog", default="thin,none")
    ap.add_argument("--young", default="low")
    ap.add_argument("--profiles", default="release,integration")
    ap.add_argument("--slots", type=int, default=BOXES["slots"])
    args = ap.parse_args()

    river_lines(args.wold_data, args.grow_peat)  # fail before fetching weather or growing peat
    bounds, centre = SITES[args.site]
    cache = "lake_district" if args.site == "lakes" else args.site
    swings = fetch_centre_swings(args.cache or Path(f"/tmp/{cache}_tc.csv"), centre)
    check_refusals(args.wold_data, swings, bounds)

    read_at = sorted({int(x) for x in args.read.split(",") if int(x) <= args.years} | {args.years})
    seeds = [int(x) for x in args.seeds.split(",")]
    bogs = args.bog.split(",")
    youngs = args.young.split(",")
    profiles = args.profiles.split(",")

    peat = {}
    if args.grow_peat:
        import wold
        from lake_peat import grow

        store = str(args.wold_data / "natural")
        probe = wold.MapGround(store, bounds)
        fields = wold.store.fetch(bounds, "open", store).fields
        for profile in profiles:
            peat[profile] = grow(args.wold_data, probe, fields, profile, lowland=args.site == "breckland")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as fh:
        for bog in bogs:
            for yend in youngs:
                for seed in seeds:
                    for prof in profiles:
                        res = run_one(args.wold_data, swings, prof, bog, yend, seed, args.years, read_at, slots=args.slots, grown=peat.get(prof), site=args.site)
                        line = json.dumps(res, allow_nan=False)
                        fh.write(line + "\n")
                        fh.flush()
                        last = res["at"][args.years]
                        print(
                            f"[{prof:11s} bog={bog:4s} young={yend:4s} seed={seed}] "
                            f"{res['seconds']:5.1f}s slots={res['peak_slots']}/{res['slots']} "
                            f"PET={res['ground_diag']['pet_mm_yr']}mm | "
                            f"off_bog {last['off_bog'].get('ba_m2ha', 'absent')} m²/ha {last['off_bog'].get('stems_ha', '-')} stems/ha | "
                            f"bog {last['bog'].get('ba_m2ha', 'absent')} m²/ha {last['bog'].get('stems_ha', '-')} stems/ha",
                            flush=True,
                        )


if __name__ == "__main__":
    main()
