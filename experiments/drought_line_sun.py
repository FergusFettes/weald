"""Building (carried, no fresh proof). Carry drought-line slopes to FAO-56 Penman-Monteith ("sun") PET (issue #37).

uv run --with-editable PATH_TO_WOLD python experiments/drought_line_sun.py DEAL.csv CACHE_DIR

Fetches open NOAA ITRDB (-rwl-noaa.txt) files for the fit and judge codes in wold's drought_line_deal.csv
and their TerraClimate monthly series into CACHE_DIR, checks reproduction of warmth and runs slopes, and prints
the carried sun (FAO-56 Penman-Monteith) slopes and already-open judging-half diagnostics. See drought_line_sun.yaml.
"""

import csv
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from functools import cache, lru_cache
from pathlib import Path

import numpy as np

from weald.processes import water as w_water
from weald.taxa.library import load

ITRDB_BASE = "https://www.ncei.noaa.gov/pub/data/paleo/treering/measurements/europe"
TERRACLIMATE = "http://thredds.northwestknowledge.net:8080/thredds/dodsC/agg_terraclimate_{}_1950_CurrentYear_GLOBE.nc"
VARIABLES = ("tmax", "tmin", "ppt", "pet")
FIRST_YEAR, REACH = 1950, 3
BEFORE, DRIEST, LEAST_TREES, LEAST_SHORT, LEAST_LOSS = 5, 0.1, 10, 0.1, 0.05
STORE, BASE = 170.0, (1971, 2010)
LEAF = np.isin(np.arange(12), range(3, 10))  # April to October
SPECIES_MAP = {"QURO": "oak", "QUPE": "oak", "QUSP": "oak", "FASY": "beech", "PISY": "pine"}


def _ask(var: str, what: str, kind: str = "ascii") -> str:
    url = f"{TERRACLIMATE.format(var)}.{kind}" + (f"?{what}" if what else "")
    req = urllib.request.Request(url, headers={"User-Agent": "weald"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read().decode("utf-8")


@lru_cache(maxsize=1)
def _axes():
    def axis(name):
        return np.array(_ask("ppt", name).split(f"{name}[")[-1].split("\n", 1)[1].replace("\n", " ").split(","), float)

    return axis("lat"), axis("lon"), len(axis("time"))


@cache
def _packing(var: str):
    text = _ask(var, "", "das").split(f"    {var} {{")[1].split("}")[0]
    return tuple(float(re.search(rf"\b{k} (\S+);", text).group(1)) for k in ("scale_factor", "add_offset", "_FillValue"))


def _series(var: str, i: int, j: int, n: int) -> np.ndarray:
    text = _ask(var, f"{var}.{var}[0:1:{n - 1}][{i}:1:{i}][{j}:1:{j}]")
    v = np.array([float(x) for x in re.findall(r"^\[\d+\]\[0\], (\S+)$", text, re.M)])
    if len(v) != n:
        raise ValueError(f"terraclimate {var}: {len(v)} != {n}")
    scale, offset, fill = _packing(var)
    return np.where(v == fill, np.nan, v * scale + offset)


def fetch_itrdb(place: str, out_dir: Path) -> Path | None:
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{place}.txt"
    if out.exists() and out.stat().st_size > 100:
        return out
    url = f"{ITRDB_BASE}/{place.lower()}-rwl-noaa.txt"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "weald"})
        with urllib.request.urlopen(req, timeout=30) as r:
            data = r.read()
        if len(data) > 100:
            out.write_bytes(data)
            return out
    except Exception:
        return None
    return None


def fetch_tc(lat: float, lon: float, tc_dir: Path) -> Path:
    tc_dir.mkdir(parents=True, exist_ok=True)
    out = tc_dir / f"{lat:.3f}_{lon:.3f}.csv"
    if out.exists() and out.stat().st_size > 1000:
        return out
    lats, lons, n = _axes()
    n -= n % 12
    i0, j0 = int(np.abs(lats - lat).argmin()), int(np.abs(lons - lon).argmin())
    near = sorted(
        ((i, j) for i in range(i0 - REACH, i0 + REACH + 1) for j in range(j0 - REACH, j0 + REACH + 1)),
        key=lambda p: np.hypot(lats[p[0]] - lat, (lons[p[1]] - lon) * np.cos(np.radians(lat))),
    )
    i, j = next(p for p in near if np.isfinite(_series("ppt", *p, 12)).all())
    cols = [_series(v, i, j, n) for v in VARIABLES]
    tmp = out.with_suffix(".tmp")
    with tmp.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["year", "month", *VARIABLES, "node_lat", "node_lon"])
        for k in range(n):
            w.writerow([FIRST_YEAR + k // 12, k % 12 + 1, *[f"{c[k]:.2f}" for c in cols], f"{lats[i]:.5f}", f"{lons[j]:.5f}"])
    tmp.replace(out)
    return out


def parse_itrdb(path: Path):
    txt = path.read_text(encoding="latin1", errors="replace")
    sp = re.search(r"Tree_Species_Code:\s*(\S+)", txt).group(1)
    kind = SPECIES_MAP.get(sp)
    if kind is None:
        return None
    lat = float(re.search(r"Northernmost_Latitude:\s*([-\d.]+)", txt).group(1))
    lon = float(re.search(r"Easternmost_Longitude:\s*([-\d.]+)", txt).group(1))
    if 49.9 < lat < 61.5 and -11 < lon < 1.8:
        raise ValueError(f"{path.stem} lies inside excluded Britain/Ireland/France box")
    lines = [ln for ln in txt.splitlines() if ln.strip() and not ln.startswith("#")]
    years, rows = [], []
    for ln in lines[1:]:
        parts = ln.split("\t")
        yr = int(float(parts[0]))
        if yr < 1956:
            continue
        years.append(yr)
        rows.append([np.nan if x.strip() in ("", "NA", "nan", "-999", "-9999") else float(x) for x in parts[1:]])
    if not rows:
        return None
    years, mat = np.array(years, int), np.array(rows, float)
    present, best = np.isfinite(mat), None
    for i0 in range(len(years)):
        for i1 in range(len(years) - 1, i0 + 9, -1):
            both = present[i0 : i1 + 1].all(axis=0)
            if both.sum() >= LEAST_TREES:
                span = i1 - i0 + 1
                if best is None or span > best[0]:
                    best = (span, i0, i1, both)
                break
    if best is None:
        return None
    _, i0, i1, both = best
    return {"place": path.stem, "kind": kind, "lat": lat, "lon": lon, "years": years[i0 : i1 + 1], "grew": mat[i0 : i1 + 1, both].mean(axis=1)}


def bucket_index(pr, pet, tas, store, leaf):
    out = np.full(pr.shape[:2], np.nan)
    for y in range(1, pr.shape[1]):
        w, snow = np.full(len(pr), float(store)), 0.0
        for k in (y - 1, y):
            e_sum = d_sum = 0.0
            for m in range(12):
                p, t = pr[:, k, m], tas[:, k, m]
                caught = w_water.TM_ICPT * p
                white = (p - caught) * np.clip((w_water.T_RAIN - t) / (w_water.T_RAIN - w_water.T_SNOW), 0, 1)
                melt = np.minimum(w_water.thaw(t, 0.0, "forclim", np), snow)
                snow = snow + white - melt
                d = np.maximum(pet[:, k, m] - caught, 0)
                e = np.minimum(w_water.TM_CW * w / store, d)
                w = np.clip(w + p - caught - white + melt - e, 0, store)
                on = (t >= w_water.TM_DTT) & (LEAF[m] or not leaf)
                e_sum, d_sum = e_sum + e * on, d_sum + d * on
        out[:, y] = np.where(d_sum > 0, e_sum / np.maximum(d_sum, 1e-9), 1.0)
    return out


def evap(form, warmth, penman, base):
    if form == "warmth":
        return warmth
    if form == "sun":
        return penman
    if form == "runs":
        mean = lambda a: a[..., base, :].mean(-2, keepdims=True)  # noqa: E731
        return mean(warmth) * penman / np.maximum(mean(penman), 1e-9)
    raise ValueError(form)


def main(deal_csv: str, cache_dir: str):
    from wold.sources.climate import thornthwaite

    cache_path = Path(cache_dir)
    itrdb_dir, tc_dir = cache_path / "itrdb", cache_path / "terraclimate"
    deal = {r["place"]: r["half"] for r in csv.DictReader(open(deal_csv))}
    places = [p for p, h in deal.items() if h in ("fit", "judge")]
    with ThreadPoolExecutor(12) as ex:
        paths = [p for p in ex.map(lambda pl: fetch_itrdb(pl, itrdb_dir), places) if p is not None]
    recs = [r for p in sorted(paths) if (r := parse_itrdb(p)) is not None]
    coords = sorted({(r["lat"], r["lon"]) for r in recs})
    _axes()
    for v in VARIABLES:
        _packing(v)
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(lambda c: fetch_tc(c[0], c[1], tc_dir), coords))

    def load_tc(lat, lon):
        a = np.genfromtxt(tc_dir / f"{lat:.3f}_{lon:.3f}.csv", delimiter=",", names=True)
        c = {k: a[k].reshape(-1, 12) for k in ("year", *VARIABLES)}
        return {"years": c["year"][:, 0].astype(int), "tas": (c["tmax"] + c["tmin"]) / 2, "pr": c["ppt"], "pet": c["pet"]}

    lib = load()
    kdrtol = {k: float(np.asarray(lib.value("kdrtol"))[list(lib.names).index(k)]) for k in ("oak", "beech", "pine")}

    for form in ("warmth", "runs", "sun"):
        rows = {"fit": [], "judge": []}
        for rec in recs:
            c = load_tc(rec["lat"], rec["lon"])
            at = {int(y): n for n, y in enumerate(c["years"]) if n}
            pet = evap(form, thornthwaite(c["tas"], np.full(len(c["tas"]), rec["lat"])), c["pet"], (c["years"] >= BASE[0]) & (c["years"] <= BASE[1]))
            idx = bucket_index(c["pr"][None], pet[None], c["tas"][None], STORE, rec["kind"] != "pine")[0]
            cnt = dict(zip(rec["years"].tolist(), rec["grew"].tolist()))
            ys = [y for y in cnt if y in at and all(b in cnt and b in at for b in range(y - BEFORE, y))]
            if not ys:
                continue
            k = np.array([at[y] for y in ys])
            before = k[:, None] - np.arange(1, BEFORE + 1)
            lost = 1 - np.array([cnt[y] / np.mean([cnt[b] for b in range(y - BEFORE, y)]) for y in ys])
            short, shorts = 1 - idx[k], 1 - idx[before]
            n = max(1, round(DRIEST * len(ys)))
            dry, worst = np.argsort(-short, kind="stable")[:n], np.argsort(-lost, kind="stable")[:n]
            g = np.sqrt(1 / (1 + (np.maximum((1 - idx) / kdrtol[rec["kind"]], 0) / 0.75) ** 4))
            rows[deal[rec["place"]]].append({
                "kind": rec["kind"], "place": rec["place"], "lat": rec["lat"], "lon": rec["lon"], "years": np.array(ys),
                "lost": lost, "short": short, "shorts": shorts, "dry": dry, "worst": worst,
                "is_dry": short[dry].mean() >= LEAST_SHORT, "graded": 1 - g[k] / np.maximum(g[before].mean(1), 1e-9),
            })
        ends, iqrs, ns = {}, {}, {}
        for kind in ("oak", "beech", "pine"):
            own = [p for p in rows["fit"] if p["kind"] == kind and p["is_dry"]]
            ns[kind], ends[kind], iqrs[kind] = len(own), {}, {}
            for end, which in (("kind", "dry"), ("hard", "worst")):
                each = [p["lost"][p[which]].mean() / (p["short"][p["dry"]].mean() - p["shorts"][p["dry"]].mean() + p["lost"][p[which]].mean() * p["shorts"][p["dry"]].mean()) for p in own]
                ends[kind][end] = float(np.round(np.median(each), 2))
                iqrs[kind][end] = (float(np.round(np.quantile(each, 0.25), 2)), float(np.round(np.quantile(each, 0.75), 2)))
        lent = {"kind": min(v["kind"] for v in ends.values()), "hard": max(v["hard"] for v in ends.values())}
        print(f"{form:7s} n={ns} slopes={ends} lent={lent} iqr={iqrs}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
