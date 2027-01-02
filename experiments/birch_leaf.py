"""Building, issue 1. Birch on its measured leaf alone (leaf_stem forrester2017_birch) where birch meets pine: Highland ground dry and
bog, and a stand-in for the dry east. Forecast and record: birch_leaf.yaml.
GUSTS=<wold's Rannoch gusts> uv run python experiments/birch_leaf.py run out.jsonl SIDE_BY_SIDE [dry|bog|closed]
uv run python experiments/birch_leaf.py one INDEX LENT|1.23 OFF|LEAF END SEED     one dry-east run, a JSON line
uv run python experiments/birch_leaf.py tell out.jsonl

The dry east here is 16 hectares on bare ground, a stand each, 15 kinds, seed landing as in sun_boxes.py. wold's boxes cannot be run
where HadUK is not to hand, so each run is given one drought index, as the stored runs had it by zone (sun_boxes.jsonl), every year
the same. The preset's own arm is read beside those stored runs first."""
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

import numpy as np

ROOT = Path(__file__).parents[1]
LEAF = {"off": "off", "leaf": "forrester2017_birch"}
ENDS, SEEDS, READ = ("low", "middle", "high"), (1, 2, 3), (50, 100, 200, 400)
# yearly drought index by the sun, and the stored zone it is read beside
ZONES = {"0.747": ("Wicken", "lower_slope"), "0.824": ("Breckland", "mid_slope"), "0.927": ("Wicken", "floodplain"), "0.979": ("Breckland", "floodplain")}
BOG = {"dry ground": ("whole", "0.05"), "bog, water at 5 cm": ("whole+bog+peat", "0.05"), "bog, water at 17 cm": ("whole+bog+peat", "0.17"),
       "bog at 17 cm, trial's seedlings": ("whole+bog+peat+birchpaired+shared", "0.17")}


def one(index, slope, leaf, end, seed):
    from weald.bench.common import make, recipe, taxa
    from weald.ground.synthetic import SyntheticGround
    from weald.processes import rates
    from weald.run.boxes import REP, boxes

    t0, M, lib = time.time(), 4, taxa()
    g = SyntheticGround.sites([{"t_mean": 9.9, "t_amp": 6.7, "precip": 620.0}] * M, patches=M, cell_m=100.0, pet_form="sun")
    crop = 0.05 * np.asarray(rates.counted_crop(list(lib.names), lib.arrays(("seed_m2",))["seed_m2"]), float)  # lake_district_sun.EXT_SEED_SHARE

    def forcing(years):
        f = {k: np.asarray(v)[:, :, :, [1]] if np.ndim(v) >= 4 and np.shape(v)[3] == len(g.classes) else v for k, v in g.forcing(years).items()}
        sh = np.shape(f["t_cold"])
        worst = [36.0 - 3.9 * 3.3 + np.random.default_rng([seed, 34, y]).gumbel(0.0, 3.3) for y in years]  # GUESS: card2.WIND's lowland gusts
        return f | {"site_fraction": np.ones(sh + (1,)), "aet_pet_tm": np.full(sh + (1,), index), "gust_50": np.full(sh + (1,), 36.0),
                    "gust": np.broadcast_to(np.array(worst)[:, None, None, None], sh + (1,)).copy(), "dams": np.full(sh, 12.2), "gyc_share": np.ones(sh),
                    "seed_in": np.broadcast_to(crop, sh + (len(crop),)).copy()}

    ground = type("G", (), {"pet_form": "sun", "grid": g.grid, "classes": (g.classes[1],), "static": g.static,
                            "forcing": staticmethod(forcing), "accept": staticmethod(lambda *a: None)})()
    changes = {"slots": 3072, "leaf_stem": LEAF[leaf]} | ({"drought_b": (("birch", float(slope)),)} if slope != "lent" else {})
    cfg, name = boxes(young_end=end, seedling_end="hill", bog="none", drought_slopes="sun", changes=changes | rates.old_oak(end, lib.names),  # oak as the stored runs had it
                      edges="wrapped", light_even=True, seed_rain=0.0)
    r = make(recipe(REP), ground, lib=lib, **cfg)
    m, p, st, yr, peak, at = r.model, r.model.live(r.params), r.init_state(0), 0, 0, {}
    for t in READ:
        for y in range(yr, t, 10):
            st, _, _ = r.run(range(y, y + 10), state=st, seed=seed)
            peak = max(peak, int((np.asarray(st["n"]) > 0).sum(-1).max()))
        yr = t
        h, n, q, _ = m._elements(st, p)
        n = np.broadcast_to(np.asarray(n), np.shape(h)) * np.asarray(m.speaks(st["frac"]))[..., None] / M**2
        d, tx = np.asarray(rates.stem_dbh(h, q)), np.asarray(st["tx"])
        floor = float(np.exp(-np.asarray(m._tau(st, h, st["n"], q, m.stand_area(st["frac"]))).sum(-1)).mean())
        at[t] = {"trunk": {k: round(float((n * np.pi * (d / 200) ** 2 * (tx == j)).sum()), 3) for j, k in enumerate(lib.names)},
                 "stems7": {k: round(float((n * (d >= 7) * (tx == j)).sum()), 1) for j, k in enumerate(lib.names)}, "floor_light": round(floor, 4)}
    print(json.dumps({"peak": peak, "slots": 3072, "name": name, "at": at, "seconds": round(time.time() - t0)}), flush=True)


def jobs(part):
    for s in SEEDS:
        for end in ENDS:
            for leaf in LEAF:
                if part in ("", "dry"):
                    for index in ZONES:
                        for slope in ("lent", "1.23"):
                            yield {"bench": f"dry {index} {slope}", "leaf": leaf, "end": end, "seed": s}, {}, ["experiments/birch_leaf.py", "one", index, slope, leaf, end, str(s)]
                if part in ("", "bog"):
                    for name, (arm, depth) in BOG.items():
                        yield ({"bench": name, "leaf": leaf, "end": end, "seed": s}, {"READ": "100,200,400,1000", "DEPTH": depth, "SLOTS": "6144"},
                               ["experiments/highland_balance.py", arm + ("+birchleaf" if leaf == "leaf" else "+oldleaf"), end, str(s)])
                if part in ("", "closed"):
                    also = json.dumps({"leaf_stem": LEAF[leaf]})
                    for place in ("rannoch", "lowland"):
                        yield {"bench": f"closed birch, {place}", "leaf": leaf, "end": end, "seed": s}, {"PLACE": place, "READ": "20,40,60,80,100", "ALSO": also}, ["bench_box/rannoch_ba.py", "birch", end, str(s)]
                    if end == "middle":
                        yield {"bench": "twelve kinds", "leaf": leaf, "end": end, "seed": s}, {"ALSO": also}, ["bench_box/mix_cell.py", end, str(s)]


def run(out, side, part=""):
    cores = Queue()
    for i in range(side):  # two cores a run
        cores.put(f"{2 * i},{2 * i + 1}")

    def go(job):
        tag, env, args = job
        on = cores.get()
        try:
            got = subprocess.run(["taskset", "-c", on, sys.executable, *args], cwd=ROOT, env=os.environ | env, capture_output=True, text=True)
        finally:
            cores.put(on)
        rows = [json.loads(x) for x in got.stdout.splitlines() if x.startswith("{")]
        if got.returncode or not rows:
            print("FAILED", tag, got.stderr[-600:], flush=True)
            return None
        if "rows" in rows[0]:  # highland_balance prints a line a reading
            rows = [{"peak": max(x["peak"] for x in rows), "slots": 6144, "at": {str(x["year"]): {"trunk": {k: v["ba"] for k, v in x["rows"].items()}, "trunk5": {k: v["ba5"] for k, v in x["rows"].items()},
                                                                                             "stems": {k: v["stems"] for k, v in x["rows"].items()}} for x in rows}}]
        return tag | {k: v for k, v in rows[-1].items() if k not in ("end", "seed")}

    todo = list(jobs(part))
    with ThreadPoolExecutor(side) as pool:
        rows = list(pool.map(go, todo))
    Path(out).write_text("".join(json.dumps(r) + "\n" for r in rows if r))
    print(f"{sum(r is not None for r in rows)} of {len(todo)} runs", flush=True)
    return int(any(r is None for r in rows))


def share(t, k):
    return 100 * t.get(k, 0.0) / max(sum(t.values()), 1e-9)


def tell(path):
    by = defaultdict(dict)
    for r in map(json.loads, open(path)):
        if r.get("peak", 0) >= r.get("slots", 1):
            print("SLOTS FULL", r["bench"], r["leaf"], r["end"], r["seed"])
        by[r["bench"], r["end"]][r["leaf"], r["seed"]] = r["at"]
    for (bench, end), runs in by.items():
        print(f"\n{bench}, {end}")
        for year in next(iter(runs.values())):
            cells = []
            for leaf in LEAF:
                rows = [runs[leaf, s][year] for s in SEEDS if (leaf, s) in runs]
                if "trunk" in rows[0]:
                    key = "trunk5" if "trunk5" in rows[0] else "trunk"  # the open pinewoods were counted from 5 cm
                    cells.append(f"{leaf}: pine {[round(share(r[key], 'pine'), 1) for r in rows]} birch {[round(share(r[key], 'birch'), 1) for r in rows]} trunk {[round(sum(r[key].values()), 1) for r in rows]}")
                else:
                    keys = [k for k in ("ba_ha", "stems7_ha", "qmd", "top_h", "floor_light", "kinds_5pct_whole", "whole_share") if k in rows[0]]
                    cells.append(f"{leaf}: " + " ".join(f"{k} {[r[k] for r in rows]}" for k in keys))
            print(f"  {year:>4}  " + "\n        ".join(cells))


if __name__ == "__main__":
    if sys.argv[1] == "one":
        one(float(sys.argv[2]), *sys.argv[3:6], int(sys.argv[6]))
    elif sys.argv[1] == "run":
        sys.exit(run(sys.argv[2], int(sys.argv[3]), *sys.argv[4:5]))
    else:
        tell(sys.argv[2])
