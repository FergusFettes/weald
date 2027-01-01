"""Building #11. Riverside stands on wold's water under a low and a high flood limit for each kind (flood_range.yaml).

uv run python experiments/flood_range.py run GROUND_DIR LIMITS.csv OUT.csv SEED ends|kinds [--place floodplain|riverbank] [--years 100] [--no-deaths] [--wet-days direct|direct_or_flood] [--small]
uv run python experiments/flood_range.py read OUT.csv ...
uv run python experiments/flood_range.py limits LIMITS.csv

GROUND_DIR holds flood_range_ground.py's files. LIMITS.csv is the published figure, not in git: its licence is not known."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

SITES = ("Rannoch", "Carlisle", "Fylde", "Wicken", "Breckland")
PLACES = ("riverbank", "floodplain")
FIGURE = {"birch": "Betula pendula", "pine": "Pinus sylvestris", "hazel": "Corylus avellana", "oak": "Quercus robur", "alder": "Alnus glutinosa", "lime": "Tilia spp.",
          "ash": "Fraxinus excelsior", "beech": "Fagus sylvatica", "rowan": "Sorbus aucuparia", "white_willow": "Salix alba"}
SEASON = 183.0  # days, April to September, rates.WET_SEASON; assumed to be the figure's growing season
SHORT, LONG = 165.0, 290.0  # days over 10 C at the coolest and over 5 C at the warmest of the four lowland boxes, rounded (flood_range.yaml)
DAYS = (0.0, 2.2, "2.2 by years", 5.0, 10.0, 20.0, 40.0, 80.0)
YEAR_SD = 0.9  # log spread of a year's flood days about 2.2, so that one year in fifty has 4.2 times the mean (wold experiments/floods.yaml: 4.3)
SQUARES = 4


def shares(path):
    """Per kind, from the figure: the shortest and longest top of the range without deaths, and the longest flood drawn at all; % of the season."""
    rows = list(csv.DictReader(open(path)))
    if len(rows) != 34:
        raise ValueError(f"{len(rows)} rows, not 34")
    out = {}
    for kind, name in FIGURE.items():
        r = [x for x in rows if x["species"] == name]
        free = [float(x["no_deaths_to_pct"]) for x in r]
        out[kind] = min(free), max(free), max(free + [float(x["deaths_to_pct"]) for x in r if x["deaths_to_pct"]])
    return out


def arms(lib, path, what):
    names, today = list(lib.names), np.asarray(lib.arrays(("flood_lim",))["flood_lim"], float)
    got = shares(path)

    def end(which, season, elm=None):
        lim = today.copy()
        for k, v in got.items():
            lim[names.index(k)] = v[which] / 100 * season
        if elm is not None:
            lim[names.index("elm")] = elm
        return lim

    if what == "kinds":
        out = {"today": today}
        for i, k in enumerate(names):
            for label, by in (("half", 0.5), ("double", 2.0)):
                lim = today.copy()
                lim[i] *= by
                out[f"{k} {label}"] = lim
        return out
    return {"today": today, "all half": today / 2, "all double": today * 2, "low": end(0, SEASON), "high": end(2, SEASON), "high, no deaths": end(1, SEASON),
            "low, short season": end(0, SHORT), "high, long season": end(2, LONG), "low, elm 11": end(0, SEASON, 11.0), "high, elm 11": end(2, SEASON, 11.0)}


def pick(ground, place, n):
    """n squares of each box, at even steps of that place's area ranked by its April water, with their water, warmth, rain and soil."""
    rows = []
    for site in SITES:
        z = np.load(Path(ground) / f"ground-{site}.npz")
        j = PLACES.index(place)
        area, depth = z["frac"][:, j], z["depth"][:, j]
        order = np.argsort(depth[:, 3], kind="stable")
        at = np.cumsum(area[order]) / area.sum()
        for q in (np.arange(n) + 0.5) / n:
            i = order[np.searchsorted(at, q)]
            rows.append({"site": site, "depth": depth[i], "tas": z["tas"][i], "pr": z["pr"][i], "base": z["base"][i, j]})
    return rows


def run(a):
    from weald.bench.agreement import RIPARIAN
    from weald.bench.common import runner
    from weald.ground.contract import Grid
    from weald.ground.synthetic import SyntheticGround
    from weald.taxa.library import load

    rows = pick(a.ground, a.place, 1 if a.small else SQUARES)
    years = 10 if a.small else a.years
    rng = np.random.default_rng(11)
    by_year = 2.2 * np.exp(rng.normal(-YEAR_SD**2 / 2, YEAR_SD, years))
    by_year *= 2.2 / by_year.mean()

    class Bank(SyntheticGround):
        def _climate(self, year):
            tas, _, _ = super()._climate(year)
            tas, pr = (np.broadcast_to(np.array([r[k] for r in rows])[:, None], tas.shape) for k in ("tas", "pr"))
            from weald.processes import water
            return tas, pr, water.thornthwaite(tas, np.full(self.grid.shape, self.lat))

        def forcing(self, yrs):
            f = super().forcing(yrs)
            shape = f["site_fraction"].shape
            f["water_depth"] = np.broadcast_to(np.array([r["depth"] for r in rows])[:, None, None], shape + (12,))
            f["flood_days"] = np.stack([np.broadcast_to(np.array([by_year[y % years] if isinstance(d, str) else d for d in DAYS])[:, None], shape[1:]) for y in yrs])
            return f

    g = Bank(Grid(len(rows), len(DAYS), 100.0), classes=(RIPARIAN,), site_fraction=np.ones(1),
             class_overrides={"scour": 0.0, "base_status": np.array([r["base"] for r in rows])[:, None, None]})
    lib = load("british15+riparian")
    from weald.run.boxes import BOG
    r = runner("bins", g, lib=lib, seed_rain=1.0, disturbance="none", **BOG["thin"], wet_adults=not a.no_deaths, wet_days=a.wet_days)
    todo = arms(lib, a.limits, a.what)
    if a.small:
        todo = {k: todo[k] for k in list(todo)[:5]}
    with open(a.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["place", "site", "square", "arm", "seed", "days", "stems", "ba", *lib.names])
        for arm, limit in todo.items():
            _, raw, _ = r.run(range(years), seed=a.seed, params=r.params | {"flood_lim": np.asarray(limit, r.params["flood_lim"].dtype)})
            if not np.isfinite(raw).all():
                raise ValueError(f"{arm}: not finite")
            for i, row in enumerate(rows):
                for j, d in enumerate(DAYS):
                    stems, ba = raw[-1, i, j, 0, :, :2].T
                    w.writerow([a.place, row["site"], i, arm, a.seed, d, round(float(stems.sum()), 2), round(float(ba.sum()), 5), *(f"{v:.5f}" for v in ba)])
            fh.flush()


def read(files):
    """Woods of an arm beside today's, or the high end beside the low: half the summed difference of trunk shares, in points, by flood days."""
    rows = [x for f in files for x in csv.DictReader(open(f))]
    for place in sorted({x["place"] for x in rows}):
        tell(place, [x for x in rows if x["place"] == place])


def tell(place, rows):
    names = [k for k in rows[0] if k not in ("place", "site", "square", "arm", "seed", "days", "stems", "ba")]
    at = {}
    for x in rows:
        at.setdefault((x["arm"], x["days"], x["seed"]), {})[x["site"], x["square"]] = np.array([float(x[k]) for k in names])
    seeds, days, every = sorted({k[2] for k in at}), [str(d) for d in DAYS], list(dict.fromkeys(x["arm"] for x in rows))

    def share(v):
        return 100 * v / v.sum() if v.sum() > 0 else np.zeros_like(v)

    def wood(arm, d, s, site=None):
        return sum(v for q, v in at[arm, d, s].items() if site in (None, q[0]))

    def apart(x, y, d, site=None):
        v = [float(np.abs(share(wood(x, d, s, site)) - share(wood(y, d, s, site))).sum() / 2) for s in seeds]
        return f"{np.mean(v):5.1f} ({min(v):.1f}-{max(v):.1f})"

    print(f"\n## {place}, seeds {seeds}\nflood days: " + " | ".join(days))
    noise = [np.mean([np.abs(share(wood("today", d, s)) - share(wood("today", d, t))).sum() / 2 for s in seeds for t in seeds if s < t] or [np.nan]) for d in days]
    print("seed beside seed, today: " + " | ".join(f"{v:.1f}" for v in noise))
    ends = [("high", "low"), ("high, no deaths", "low"), ("high, long season", "low, short season"), ("high, elm 11", "low, elm 11")]
    for x, y in [(x, "today") for x in every if x != "today"] + (ends if "high" in every else []):
        print(f"{x} beside {y}: " + " | ".join(apart(x, y, d) for d in days))
    for site in SITES if "high" in every else ():
        print(f"high beside low, {site}: " + " | ".join(apart("high", "low", d, site) for d in days))
    for arm in [k for k in ("today", "all half", "low", "high", "low, elm 11", "high, elm 11") if k in every]:
        for d in days:
            v = np.mean([wood(arm, d, s) for s in seeds], 0)
            print(f"  {arm}, {d}: {v.sum() / len(at[arm, d, seeds[0]]):.1f} m2/ha; " + ", ".join(f"{names[i]} {share(v)[i]:.0f}" for i in np.argsort(-v) if share(v)[i] >= 2))


def main():
    p = argparse.ArgumentParser()
    s = p.add_subparsers(dest="do", required=True)
    r = s.add_parser("run")
    for k in ("ground", "limits", "out"):
        r.add_argument(k)
    r.add_argument("seed", type=int)
    r.add_argument("what", choices=("ends", "kinds"))
    r.add_argument("--place", choices=PLACES, default="floodplain")
    r.add_argument("--years", type=int, default=100)
    r.add_argument("--small", action="store_true")
    r.add_argument("--no-deaths", action="store_true")
    r.add_argument("--wet-days", default="direct")
    s.add_parser("read").add_argument("files", nargs="+")
    s.add_parser("limits").add_argument("limits")
    a = p.parse_args()
    if a.do == "run":
        run(a)
    elif a.do == "read":
        read(a.files)
    else:
        from weald.taxa.library import load
        lib = load("british15+riparian")
        got = arms(lib, a.limits, "ends")
        print(json.dumps({k: {x: round(float(v[i]), 1) for x, v in got.items()} for i, k in enumerate(lib.names)}, indent=1))


if __name__ == "__main__":
    main()
