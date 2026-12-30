"""Building (carried, no fresh proof). Carry drought-line slopes to FAO-56 Penman-Monteith ("sun") PET (issue #37).

uv run --with-editable PATH_TO_WOLD python experiments/drought_line_sun.py DEAL.csv CACHE_DIR [SPAN]

Fetches open NOAA ITRDB (-rwl-noaa.txt) files for the fit and judge codes in wold's drought_line_deal.csv
and their TerraClimate monthly series into CACHE_DIR. For each evaporation (warmth, runs, sun) it prints:
the fitting-half slopes with IQRs, flat losses and nil-growth shortages; the same fit on the judging half;
marks 1 to 4 on the already-open judging half, scored as in wold's experiments/drought_line.py `judge`;
and a range proxy on the fetched ITRDB sites themselves. Every number in drought_line_sun.yaml's fit,
judge, marks and range-proxy lines is printed by this run. SPAN is `longest` (default: longest span with
the same >= 10 cores all through) or `most` (span with the most such cores), the span-choice probe.
A download that fails is named and stops the run, except the one code known not to be at that filename.
"""

import csv
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from functools import cache, lru_cache
from pathlib import Path

import numpy as np

from weald.processes import rates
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
KNOWN_MISSING = {"FIN112"}  # in the deal's judging half, but not at the -rwl-noaa.txt filename (drought_line_sun.yaml)
COUNTED = ("oak", "beech", "pine")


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


def fetch_itrdb(place: str, out_dir: Path) -> tuple[str, Path | None, str | None]:
    """(place, file, why not): a failure is returned, never swallowed, so `main` can name it and stop."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{place}.txt"
    if out.exists() and out.stat().st_size > 100:
        return place, out, None
    url = f"{ITRDB_BASE}/{place.lower()}-rwl-noaa.txt"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "weald"})
        with urllib.request.urlopen(req, timeout=30) as r:
            data = r.read()
    except Exception as e:
        return place, None, f"{type(e).__name__}: {e}"
    if len(data) <= 100:
        return place, None, f"only {len(data)} bytes from {url}"
    out.write_bytes(data)
    return place, out, None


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


def parse_itrdb(path: Path, span_mode: str = "longest"):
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
    if span_mode == "longest":
        for i0 in range(len(years)):
            for i1 in range(len(years) - 1, i0 + 9, -1):
                both = present[i0 : i1 + 1].all(axis=0)
                if both.sum() >= LEAST_TREES:
                    span = i1 - i0 + 1
                    if best is None or span > best[0]:
                        best = (span, i0, i1, both)
                    break
    elif span_mode == "most":  # the span-choice probe: most cores all through, then the longer span
        for i0 in range(len(years)):
            both = present[i0].copy()
            for i1 in range(i0, len(years)):
                both &= present[i1]
                span = i1 - i0 + 1
                if span >= 10 and both.sum() >= LEAST_TREES and (best is None or (int(both.sum()), span) > (best[3].sum(), best[0])):
                    best = (span, i0, i1, both.copy())
    else:
        raise ValueError(f"span must be longest or most, not {span_mode!r}")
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
                available = np.maximum(w + p - caught - white + melt, 0.0)
                w, e = w_water._forclim_step(w, store, available, d, np)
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


def line(b, short):
    return np.maximum(1 - b * short, 0)


def ours(p, b, on):
    return 1 - line(b, p["short"][on]) / np.maximum(line(b, p["shorts"][on]).mean(1), 1e-9)


def near(a, b):
    a, b = max(a, LEAST_LOSS), max(b, LEAST_LOSS)
    return b / 2 <= a <= 2 * b


def fit_ends(rows_half):
    """Median-of-places slopes, IQRs, dry-place counts, flat losses and the lent pair, for one half."""
    ends, iqrs, ns, flat = {}, {}, {}, {}
    for kind in COUNTED:
        own = [p for p in rows_half if p["kind"] == kind and p["is_dry"]]
        ns[kind], ends[kind], iqrs[kind] = len(own), {}, {}
        flat[kind] = float(np.round(np.median([p["lost"][p["dry"]].mean() for p in own]), 3)) if own else float("nan")
        for end, which in (("kind", "dry"), ("hard", "worst")):
            each = [p["lost"][p[which]].mean() / (p["short"][p["dry"]].mean() - p["shorts"][p["dry"]].mean() + p["lost"][p[which]].mean() * p["shorts"][p["dry"]].mean()) for p in own]
            ends[kind][end] = float(np.round(np.median(each), 2)) if each else float("nan")
            iqrs[kind][end] = (float(np.round(np.quantile(each, 0.25), 2)), float(np.round(np.quantile(each, 0.75), 2))) if each else (float("nan"), float("nan"))
    lent = {"kind": min(v["kind"] for v in ends.values()), "hard": max(v["hard"] for v in ends.values())}
    return ends, iqrs, ns, flat, lent


def judge(rows_judge, ends, flat, form):
    """Marks 1 to 4 on the judging half, scored as in wold's drought_line.py `judge` (no fresh stands here, so no mark 6)."""
    fails, worse, mid = {}, set(), lambda v: float(np.median(v))
    for kind in COUNTED:
        b = ends[kind]
        own = [p for p in rows_judge if p["kind"] == kind and p["is_dry"]]
        for end, which in (("kind", "dry"), ("hard", "worst")):
            counted, model = [p["lost"][p[which]].mean() for p in own], [ours(p, b[end], p["dry"]).mean() for p in own]
            ok = near(mid(model), mid(counted))
            if not ok:
                fails.setdefault(kind, set()).add(1)
            apart = np.mean([not near(m, c) for m, c in zip(model, counted, strict=True)])
            print(f"{form} 1 {kind} {end} end, {len(own)} places: counted {mid(counted):.2f}, ours {mid(model):.2f}{'' if ok else '; FAILS'}; by place {apart:.0%} outside half to twice")
        old = [(p, np.nonzero(p["years"] == 1976)[0]) for p in rows_judge if p["kind"] == kind and p["lat"] > 48 and p["lon"] < 16]
        old = [(p, on) for p, on in old if len(on)]
        if len(old) >= 3:
            counted, kind_end, hard, graded = (mid([f(p, on) for p, on in old]) for f in (lambda p, on: p["lost"][on][0], lambda p, on: ours(p, b["kind"], on)[0], lambda p, on: ours(p, b["hard"], on)[0], lambda p, on: p["graded"][on][0]))  # noqa: B023
            ok = near(hard, counted)
            if not ok:
                fails.setdefault(kind, set()).add(2)
            print(f"{form} 2 {kind} 1976, {len(old)} places: counted {counted:.2f}, hard end {hard:.2f}{'' if ok else '; FAILS'}, kind end {kind_end:.2f}, graded {graded:.2f}")
        else:
            print(f"{form} 2 {kind} 1976: {len(old)} places, told only")
        lost = np.concatenate([p["lost"][p["dry"]] for p in own])
        miss = {n: np.abs(np.concatenate([f(p) for p in own]) - lost).mean() for n, f in {"kind end": lambda p: ours(p, b["kind"], p["dry"]), "hard end": lambda p: ours(p, b["hard"], p["dry"]), "one flat loss": lambda p: np.full(len(p["dry"]), flat[kind]), "graded": lambda p: p["graded"][p["dry"]]}.items()}  # noqa: B023
        if miss["kind end"] >= miss["graded"]:
            worse.add(kind)
        print(f"{form} 3, 4 {kind}, {len(lost)} dry years, mean miss: " + ", ".join(f"{n} {v:.3f}" for n, v in miss.items()) + f"; {'earns its shortage' if miss['kind end'] < miss['one flat loss'] else 'that a worse shortage takes more is NOT shown'}{'; NO BETTER THAN GRADED' if kind in worse else ''}")
    print(f"{form} marks 1, 2 fails: {({k: sorted(v) for k, v in fails.items()} or 'none')}; no better than graded: {sorted(worse) or 'none'}")


def range_proxy(rows_both, ends, form):
    """Hard-end growth under a quarter in over a third of years, on the fetched sites' own index years (a proxy: wold's mark 5 uses range stands)."""
    for kind in COUNTED:
        own = [p for p in rows_both if p["kind"] == kind]
        over = np.mean([((line(ends[kind]["hard"], p["short_all"]) < 0.25).mean() > 1 / 3) for p in own]) if own else float("nan")
        yrs = f"{min(p['short_years'][0] for p in own)}-{max(p['short_years'][1] for p in own)}" if own else "no years"
        print(f"{form} range proxy {kind} hard end, {len(own)} fetched sites ({yrs}): growth under a quarter in over a third of years at {over:.0%} on 170 mm")


def main(deal_csv: str, cache_dir: str, span_mode: str = "longest"):
    from wold.sources.climate import thornthwaite

    cache_path = Path(cache_dir)
    itrdb_dir, tc_dir = cache_path / "itrdb", cache_path / "terraclimate"
    deal = {r["place"]: r["half"] for r in csv.DictReader(open(deal_csv))}
    places = [p for p, h in deal.items() if h in ("fit", "judge")]
    with ThreadPoolExecutor(12) as ex:
        fetched = list(ex.map(lambda pl: fetch_itrdb(pl, itrdb_dir), places))
    missing = [(pl, why) for pl, path, why in fetched if path is None]
    for pl, why in missing:
        print(f"missing {pl} ({deal[pl]} half): {why}", file=sys.stderr)
    unexpected = [pl for pl, _ in missing if pl not in KNOWN_MISSING]
    if unexpected:
        raise SystemExit(f"stopping: {len(unexpected)} unexpected downloads failed ({', '.join(sorted(unexpected))}); a fit on fewer places would not be the recorded one. Only {sorted(KNOWN_MISSING)} may be missing.")
    paths = [path for _, path, _ in fetched if path is not None]
    recs = [r for p in sorted(paths) if (r := parse_itrdb(p, span_mode)) is not None]
    dropped = sorted({p.stem for p in paths} - {r["place"] for r in recs})
    print(f"span={span_mode}; fetched {len(paths)} of {len(places)} fit+judge codes; parsed {len(recs)}; dropped at parse (kind outside oak/beech/pine, or no span with >= {LEAST_TREES} cores): {dropped or 'none'}")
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
            g = np.sqrt(1 / (1 + (np.maximum((1 - idx) / kdrtol[rec["kind"]], 0) / rates.DROUGHT_HALF) ** rates.DROUGHT_N))
            rows[deal[rec["place"]]].append({
                "kind": rec["kind"], "place": rec["place"], "lat": rec["lat"], "lon": rec["lon"], "years": np.array(ys),
                "lost": lost, "short": short, "shorts": shorts, "dry": dry, "worst": worst, "short_all": (1 - idx[1:])[np.isfinite(idx[1:])], "short_years": (int(c["years"][1:][np.isfinite(idx[1:])][0]), int(c["years"][1:][np.isfinite(idx[1:])][-1])),
                "is_dry": short[dry].mean() >= LEAST_SHORT, "graded": 1 - g[k] / np.maximum(g[before].mean(1), 1e-9),
            })
        ends, iqrs, ns, flat, lent = fit_ends(rows["fit"])
        nil_at = {kind: {end: round(1 / ends[kind][end], 2) for end in ("kind", "hard")} for kind in COUNTED}
        print(f"{form:7s} fit n={ns} slopes={ends} lent={lent} iqr={iqrs} flat={flat} nil_at={nil_at}")
        j_ends, _, j_ns, _, _ = fit_ends(rows["judge"])
        print(f"{form:7s} judge-fit n={j_ns} slopes={j_ends}")
        judge(rows["judge"], ends, flat, form)
        range_proxy(rows["fit"] + rows["judge"], ends, form)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "longest")
