"""Building. Trees on wold's water by warmth and by the sun, on wet boxes and a dry one (sun_boxes.yaml).

WOLD_RAW_PATH set; uv run --with WOLD python experiments/sun_boxes.py run STORE LINES OUT.jsonl SITE ARM YOUNG SEED [--years 200] [--slots 3072] [--peat INPUTS RUN] [--bog-water off|on] [--lent SLOPE [--lent-to KIND ...]] [--wet-guess SHARE] [--wet-fed SHARE] [--birch SLOPE] [--oak old] [--leaf old]
uv run python experiments/sun_boxes.py read OUT.jsonl ...

Ground, weather and storms are wold's as a release run has them: today's map with river lines, HadUK years dealt by seed on the mean of 1981 to 2010.
--oak old: oak's young as in the preset before 1 January 2027 (boxes@c9e2930c and earlier), which every record here up to that name ran at.
--leaf old: birch's leaf as in the preset up to boxes@1cf1b502; every stored run has it.
Arms: warmth, sun; with --peat, on peat grown through time by warmth: warmth, sun (the peat keeps its own evaporation)."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
BLOCK, READ = 5, (50, 100, 200, 300, 600)
SITES = {"Rannoch": (253000, 749000), "Lakes": (327000, 507000), "Carlisle": (338000, 552000), "Fylde": (340000, 440000), "Wicken": (550000, 265000), "Breckland": (582000, 278000)}
SLOPES = {"warmth": "runs", "sun": "sun"}
SUMMER, WINTER = [4, 5, 6, 7, 8], [11, 0, 1]


def today(store, raw, at, by):
    """Today's means at squares `at` of the national map, as wold's peat_own_air.py has them. `aged` gives the same for year 0 but reads past climates first."""
    from wold.grid import Grid
    from wold.history.guard import BRITAIN
    from wold.sources.climate import sunny
    from wold.store import fetch

    f = fetch(BRITAIN, "open", store).fields
    sun = sunny(raw, Grid("EPSG:27700", 1000.0, *BRITAIN), np.nan_to_num(f["elevation"].astype(float)))[at]
    warmth = f["pet"][at].astype(float)
    v = {k: f[k][at].astype(float) for k in ("tas", "pr")} | {"pet": warmth if by == "warmth" else np.where(np.isfinite(sun), sun, warmth), "pet_peat": warmth}

    def base(year):
        return v

    base.evaporation, base.peat_evaporation = by, "warmth"
    return base


def ground(a):
    import wold
    from lake_district_sun import BoxGround
    from wold.exchange import Dealt
    from wold.history.grown import Grown
    from wold.sources import Raw

    from weald.bench.common import taxa
    from weald.processes import rates

    x, y = SITES[a.site]
    box, raw = (x, y, x + 10000, y + 10000), Raw.default(download=False)
    first = wold.MapGround(a.store, box, rivers=Path(a.lines), evaporation="warmth")  # for its squares and daily range alone
    peat = a.peat is not None
    weather = Dealt(raw, *first.squares, first.fields["dtr"], today(a.store, raw, first.squares, a.arm), a.years + BLOCK, seed=a.seed)
    how = {}
    if peat:
        how = {"grown": Grown.read(Path(a.peat[0]), Path(a.peat[1]), *first.squares, start=0, bare=True), "peat_evaporation": "own"}
    if a.bog_water:  # said either way: wold's own default went from off to on in 0.2.0
        how["bog_water"] = a.bog_water == "on"
    mg = wold.MapGround(a.store, box, rivers=Path(a.lines), block=BLOCK, weather=weather, storms=a.seed, **how)
    f = wold.store.fetch(box, "open", a.store).fields
    lib = taxa()
    crop = np.asarray(rates.counted_crop(list(lib.names), lib.arrays(("seed_m2",))["seed_m2"]), float)

    class Ground(BoxGround):
        """BoxGround, which refuses a crossed evaporation, keeping the water by class and season."""

        def forcing(self, years):
            f = super().forcing(years)
            d = np.asarray(f["water_depth"], float)
            self.seen.append((d[..., SUMMER].mean((0, -1)), d[..., WINTER].mean((0, -1)), np.asarray(f["aet_pet_tm"], float).mean(0), np.asarray(f["pet"], float).sum(-1).mean(0)))
            return f

    g = Ground(mg, crop, np.nan_to_num(f["elevation"].astype(float)), f["aspect"].astype(float))
    g.seen = []
    return g, mg, lib


def run(a):
    from weald.bench.common import make, recipe
    from weald.processes import rates
    from weald.run.boxes import REP, boxes
    from weald.run.runner import per_ha

    t0 = time.time()
    g, mg, lib = ground(a)
    cfg, name = boxes(young_end=a.young, seedling_end="hill", bog="thin", drought_slopes=SLOPES[a.arm], changes={"slots": a.slots} | (rates.old_oak(a.young, lib.names) if getattr(a, "oak", None) == "old" else {}) | ({"leaf_stem": "off"} if getattr(a, "leaf", None) == "old" else {}) | ({"wet_slope_guess": a.wet_guess, "wet_slope_guess_fed": a.wet_guess} if a.wet_guess else {}) | ({"wet_slope_guess_fed": a.wet_fed} if getattr(a, "wet_fed", None) else {}) | ({"drought_b": (("birch", a.birch),)} if a.birch else {}), edges="wrapped", light_even=True, seed_rain=0.0, observe="stand")
    if a.lent:  # a look at cause, after the result: kinds whose drought slope was never counted, at this one
        uncounted = [k for k in lib.names if k not in ("oak", "beech", "pine", "alder")]
        if bad := sorted(set(a.lent_to or ()) - set(uncounted)):
            raise ValueError(f"--lent-to: {bad} are not kinds with a borrowed slope, {uncounted}")
        cfg["drought_b"] = tuple((k, a.lent) for k in a.lent_to or uncounted)
        name += f" bench: drought_b {a.lent} for {' and '.join(a.lent_to) if a.lent_to else 'kinds not counted'}"
    model = make(recipe(REP), g, lib=lib, chunk=BLOCK, **cfg)
    state, peak, at = model.init_state(0), 0, {}
    classes, dry = [c.name for c in model.classes], np.array([not c.treeless for c in model.classes])
    zones = list(classes)
    bog = np.zeros((*mg.grid.shape, len(classes)), bool)
    if a.peat is None:
        bog[mg.at] = mg.mapped_bog
        zones.append("mapped bog")
    elif not mg.parted:  # peat grown on whole squares lies in the classes of the slopes; today's bog, as no century turns in a run
        bog[mg.at] = mg.wet[:, None] & mg.under_bog
        zones.append("bog")
    if a.bog_water:  # bog_trees.yaml: the rest of the squares that hold bog apart from the squares without any
        beside = np.zeros(mg.grid.shape, bool)
        beside[mg.at] = mg.mapped_bog.any(1) if a.peat is None else mg.wet
        zones += [f"{c}, {w}" for w in ("no bog in the square", "bog in the square") for c in classes]
    for year in range(0, a.years, BLOCK):
        state, raw, area = model.run(range(year, year + BLOCK), state=state, seed=a.seed)
        peak = max(peak, int((np.asarray(state["n"]) > 0).sum(-1).max()))
        if (now := year + BLOCK) in READ or now == a.years:
            stand, land = per_ha(raw[-1], area[-1]), np.asarray(area[-1]) * dry
            h, n, q, _ = model.model._elements(state, model.model.live(model.params))
            big = (np.asarray(n) * (np.asarray(rates.stem_dbh(h, q)) >= 10)).sum(-1) / cfg["patch_m2"] * 1e4
            ground_m2 = model.model.stand_area(state["frac"])
            floor = np.asarray(model.model._light(state, model.model._tau(state, h, n, q, ground_m2))[1])  # a look at the state; no year's growth reads it
            under_oak = stand[..., lib.names.index("oak"), 1]
            water = [np.mean([s[k] for s in g.seen[-6:]], 0) for k in range(4)]  # the last thirty years
            out = {}
            for j, z in enumerate(zones):
                if "," in z:
                    c, where = z.split(", ")
                    w = np.where(np.arange(len(classes)) == classes.index(c), land, 0) * ~bog * (beside == where.startswith("bog"))[..., None]
                else:
                    w = land * bog if z in ("mapped bog", "bog") and z not in classes else np.where(np.arange(len(classes)) == j, land, 0) * ~bog
                if (all_ := float(w.sum())) <= 0:
                    continue
                mean = lambda v, w=w, all_=all_: float((np.nan_to_num(v) * w).sum() / all_)  # noqa: E731
                out[z] = {"ha": round(all_ / 1e4, 1), "summer_m": round(float(np.median(water[0][w > 0])), 3), "winter_m": round(float(np.median(water[1][w > 0])), 3), "index": round(mean(water[2]), 4),
                          "floor": round(mean(floor), 4), "floor_by_oak": round(mean(floor * under_oak) / max(mean(under_oak), 1e-9), 4),  # light at the floor: of the ground, and weighted by oak's trunk
                          "big_ha": round(mean(big), 1), "stems": {k: round(mean(stand[..., i, 0]), 2) for i, k in enumerate(lib.names)}, "trunk": {k: round(mean(stand[..., i, 1]), 4) for i, k in enumerate(lib.names)}}
            at[now] = out
    asked = round(float(np.mean([s[3][mg.at].mean() for s in g.seen])), 1)
    if a.peat and not mg.parted and not np.array_equal(bog[mg.at], mg.wet[:, None] & mg.under_bog):
        raise ValueError("the bog moved within the run")
    return {"site": a.site, "arm": a.arm, "peat": "grown, its own evaporation" if a.peat else "today's map", "young": a.young, "seed": a.seed, "years": a.years, "name": name, "oak_young": float(model.model._young_m2[lib.names.index("oak")]), "pet_form": mg.pet_form, "asked_mm": asked,
            **({"bog_water": a.bog_water} if a.bog_water else {}), **({"wet_guess": a.wet_guess} if a.wet_guess else {}), **({"wet_fed": a.wet_fed} if getattr(a, "wet_fed", None) else {}), **({"birch_slope": a.birch} if a.birch else {}), "peak_slots": peak, "slots": a.slots, "at": at, "seconds": round(time.time() - t0, 1)}


def read(files):
    """Shares of trunk at year 200 by box, peat, young end and zone: warmth to sun, and which moves pass the marks of sun_boxes.yaml."""
    rows = [json.loads(line) for f in files for line in open(f)]
    by = {(r["site"], r["peat"], r["young"], r["arm"], r["seed"]): r for r in rows}
    if len(by) != len(rows) or any(r["peak_slots"] >= r["slots"] or r["pet_form"] != SLOPES[r["arm"]] for r in rows):
        raise ValueError("a run twice, with its slots full, or on a crossed evaporation")
    wet = ("riverbank", "floodplain")

    def pool(r, zones):
        z = [r["at"]["200"][k] for k in zones if k in r["at"]["200"]]
        ha = sum(v["ha"] for v in z)
        add = lambda key: {k: sum(v["ha"] * v[key][k] for v in z) / ha for k in z[0][key]}  # noqa: E731
        return ha, add("trunk"), add("stems"), z

    def moved(w, s):
        d = s - w
        return bool((np.all(d > 0) or np.all(d < 0)) and np.abs(d).min() > np.ptp(w))

    for site, peat, young in sorted({k[:3] for k in by}):
        seeds = sorted({k[4] for k in by if k[:3] == (site, peat, young)})
        pair = {arm: [by[site, peat, young, arm, q] for q in seeds] for arm in SLOPES}
        names = [n for n in pair["warmth"][0]["at"]["200"] if "," not in n]
        zones = {"box": names, "off bog": [n for n in names if n not in ("mapped bog", "bog")], "bog": [n for n in names if n in ("mapped bog", "bog")], "bank and floodplain": [n for n in names if n in wet], "valley floor": [n for n in names if n == "valley_floor"]}
        print(f"\n{site}, {peat}, young {young}, seeds {seeds}; asked {np.mean([r['asked_mm'] for r in pair['warmth']]):.0f} to {np.mean([r['asked_mm'] for r in pair['sun']]):.0f} mm")
        for zone, keys in zones.items():
            if not any(k in names for k in keys):
                continue
            got = {arm: [pool(r, keys) for r in rs] for arm, rs in pair.items()}
            total = {arm: np.array([sum(g[1].values()) for g in v]) for arm, v in got.items()}
            tell = lambda key, got=got: " to ".join(f"{np.mean([np.average([z[key] for z in g[3]], weights=[z['ha'] for z in g[3]]) for g in got[a]]):.2f}" for a in SLOPES)  # noqa: E731
            stems = {arm: np.mean([sum(g[2].values()) for g in v]) for arm, v in got.items()}
            print(f"  {zone}, {got['warmth'][0][0]:.0f} ha: trunk {total['warmth'].mean():.1f} to {total['sun'].mean():.1f} m2/ha{' *' if moved(total['warmth'], total['sun']) else ''}; stems {stems['warmth']:.0f} to {stems['sun']:.0f}; summer water {tell('summer_m')} m, winter {tell('winter_m')}; index {tell('index')}")
            said = []
            for k in got["warmth"][0][1]:
                w, s = (100 * np.array([g[1][k] for g in got[a]]) / total[a] for a in SLOPES)
                if max(w.mean(), s.mean()) >= 1:
                    said.append((-w.mean(), f"{k} {w.mean():.1f} to {s.mean():.1f}{'*' if moved(w, s) else ''} ({' '.join(f'{x:+.1f}' for x in s - w)})"))
            print("     " + ", ".join(t for _, t in sorted(said)))
            if site == "Rannoch" and zone == "off bog":
                part = {a: [100 * g[1]["pine"] / (g[1]["pine"] + g[1]["birch"]) for g in got[a]] for a in SLOPES}
                rest = {a: [100 - 100 * (g[1]["pine"] + g[1]["birch"]) / sum(g[1].values()) for g in got[a]] for a in SLOPES}
                print(f"     pine of pine and birch {np.mean(part['warmth']):.1f} to {np.mean(part['sun']):.1f} %; other kinds {np.mean(rest['warmth']):.1f} to {np.mean(rest['sun']):.1f}. The Black Wood's plots: 65 and 77; 0")


def main():
    if sys.argv[1] == "read":
        return read(sys.argv[2:])
    p = argparse.ArgumentParser()
    for k in ("store", "lines", "out"):
        p.add_argument(k)
    p.add_argument("site", choices=SITES)
    p.add_argument("arm", choices=SLOPES)
    p.add_argument("young", choices=("low", "high", "middle"))
    p.add_argument("seed", type=int)
    p.add_argument("--years", type=int, default=200)
    p.add_argument("--slots", type=int, default=3072)
    p.add_argument("--peat", nargs=2)
    p.add_argument("--lent", type=float)
    p.add_argument("--lent-to", nargs="+", help="only these of the kinds with a borrowed slope")
    p.add_argument("--wet-guess", type=float, help="on all wet ground, unless --wet-fed is given; 0.3 is the preset before 1 January 2027")
    p.add_argument("--wet-fed", type=float, help="off very poor ground: fylde_moved.yaml")
    p.add_argument("--birch", type=float)
    p.add_argument("--oak", choices=("old",))
    p.add_argument("--leaf", choices=("old",))
    p.add_argument("--bog-water", choices=("off", "on"))
    a = p.parse_args(sys.argv[2:])
    r = run(a)
    if r["peak_slots"] >= a.slots:
        print("SLOTS FULL", a.site, a.arm, a.young, a.seed)
    with open(a.out, "a") as f:
        f.write(json.dumps(r, allow_nan=False) + "\n")
    print(a.site, a.arm, a.young, a.seed, f"{r['name']}; oak's young {r['oak_young']:g}; {r['seconds']} s, slots {r['peak_slots']} of {a.slots}, asked {r['asked_mm']} mm", {z: (v["ha"], v["summer_m"], round(sum(v["trunk"].values()), 1)) for z, v in r["at"][a.years].items()}, flush=True)


if __name__ == "__main__":
    main()
