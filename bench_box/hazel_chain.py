"""Hazel's chain under birch on Arran (orch, 26 Dec): Arran's 100 m arm (bench_box/mixing/arran-100m.json) on one window, its
own climate, soil and ground layer, no seed from outside (seed_rain 0, far off, no seed file): birch planted at 5,000 a ha at
1.3 m, hazel, oak and elm at 5 a ha as 10 cm trees (one stem on a 900 m2 patch with chance 0.45), then YEARS years.
Each year, per kind: ripe crown m2, seed made (seeds, could), the entry links (observe_entry: seed landed, young it would
make, after the room, after the light, after the fit, due after the ground layer), young placed, and young reaching 2 m
(a slot below 2 m last year and at or over it now, the same tree). Birch: stems, sizes and ages (from planting or entry)
every 50 years, recruits and deaths by cause.
args: seed out.json   env BOUNDS=x0,y0,x1,y1 (default 192000,631000,193000,632000) START=9900 YEARS=1000 ARM=change.json
Runs where WOLD_OUT is (the box): it builds the ground with wold_national's own code."""
import json, os, sys
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp

seed, out_path = int(sys.argv[1]), sys.argv[2]
HERE = Path(__file__).resolve().parent
arm = json.loads((HERE / "mixing/arran-100m.json").read_text())
for k in ("seed_file", "checkpoint", "label", "run"):
    arm.pop(k, None)
bounds = [int(v) for v in os.environ.get("BOUNDS", "192000,631000,193000,632000").split(",")]
START, YEARS = int(os.environ.get("START", 9900)), int(os.environ.get("YEARS", 1000))
arm |= {"bounds": bounds, "start": START, "years": YEARS, "seed": seed, "seed_rain": 0.0, "far": False, "N": 1, "block": [40, 40], "state_copy": "sync",
        "run": "bogs-in-parts-a1ade48-coast/arran-ring-warmth.npz", "run_covers": "part"}
arm["model"] = arm["model"] | {"observe_entry": True, "observe_due": True}
PLANT_AT = int(os.environ.get("PLANT_AT", 30))
if os.environ.get("ARM"):
    change = json.loads(Path(os.environ["ARM"]).read_text())
    arm["model"] = arm["model"] | change.pop("model", {})
    arm |= change
src = (HERE / "wold_national.py").read_text()
cut = src.index("t = time.perf_counter()\nNY, NX")
sys.argv = [str(HERE / "wold_national.py"), json.dumps(arm)]
ns = {"__name__": "wold_national_prefix", "__file__": str(HERE / "wold_national.py")}
exec(compile(src[:cut], "wold_national.py", "exec"), ns)
g, make, lib = ns["g"], ns["make"], ns["lib"]
from weald.core.model import CAUSES, RAW  # noqa: E402
from weald.processes import rates  # noqa: E402

r = make(type("B", (), {"y0": 0, "x0": 0, "ny": g.grid.ny, "nx": g.grid.nx})())
m, names = r.model, list(lib.names)
P = m.live(r.params)
st = r.init_state(0)
frac = np.asarray(st["frac"])
occ = (frac > 0) & (np.asarray(m.treeless) == 0)
rng = np.random.default_rng([seed, 4242])
st, _ = r.plant(st, "birch", np.where(occ, 5000.0 * 900 / 1e4, 0.0), 1.3, seed=seed, year=0)


def height_at(kind, d_cm):
    i = names.index(kind)
    pe = {k: v[i] for k, v in P.items() if np.ndim(v) >= 1 and np.shape(v)[0] == len(names)}
    lo, hi = 1.3, float(pe["h_max"]) * 0.999
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if float(rates.stem_dbh(jnp.asarray(mid), pe)) < d_cm else (lo, mid)
    return 0.5 * (lo + hi)


planted = {}


def put_in(st, y):
    for k in ("hazel", "oak", "elm"):
        h10 = height_at(k, 10.0)
        put = (occ & (rng.random(frac.shape) < 0.45)).astype("f4")
        st, add = r.plant(st, k, put, h10, dbh=10.0, seed=seed, year=y)
        planted[k] = {"patches": float(np.asarray(add).sum()), "h_m": round(h10, 2), "year": y}
    return st


wst = (frac * occ * float(g.grid.cell_m) ** 2 / 900.0)[..., None]  # trees a patch slot stands for
T, ripe_h = len(names), np.asarray(P["h_mat"])
W = ["birch", "hazel", "oak", "elm"]
WI = [names.index(k) for k in W]
area_ha = float((frac * occ).sum() * float(g.grid.cell_m) ** 2 / 1e4)
cols = {c: RAW.index(c) for c in ("seeds", "could", "e_seed", "e_offer", "e_room", "e_light", "e_fit", "due", "recruits", "deaths", *CAUSES)}


def host(st):
    return {k: np.asarray(jax.device_get(st[k])) for k in ("n", "h", "tx")}


prev = host(st)
born = np.where(prev["n"] > 0, 0.0, np.nan)
years_rows, birch_rows = [], []
for y in range(YEARS):
    if y == PLANT_AT:
        st = put_in(st, y)
        p0 = host(st)
        born = np.where((p0["n"] > 0) & (prev["n"] <= 0), float(y) - 50.0, born)  # a 10 cm tree, about 50
        prev = p0
    st, raw, _ = r.run(range(y, y + 1), state=st)
    raw = np.asarray(raw)[0]  # (ny, nx, C, T, RAW)
    now = host(st)
    fresh = (now["n"] > 0) & ((prev["n"] <= 0) | (now["h"] < prev["h"] - 1e-3) | (now["tx"] != prev["tx"]))
    born = np.where(fresh, float(y), np.where(now["n"] > 0, born, np.nan))
    up = (now["n"] > 0) & (prev["n"] > 0) & (now["tx"] == prev["tx"]) & (prev["h"] < 2.0) & (now["h"] >= 2.0) & ~fresh
    hp = m._elements(st, P)
    hh, pe = np.asarray(hp[0]), hp[2]
    nn = np.asarray(hp[1]) * wst
    ca = np.asarray(rates.crown_area(jnp.asarray(hh), pe))
    row = {"y": y}
    for k, i in zip(W, WI):
        mine = (now["tx"] == i) & (now["n"] > 0)
        s = lambda c: float(raw[..., i, cols[c]].sum())  # noqa: E731
        row[k] = {"ripe_ca": float((ca * nn * mine * (hh >= ripe_h[i])).sum()), "adults": float((nn * mine * (hh >= ripe_h[i])).sum()),
                  "seeds": s("seeds"), "could": s("could"), "landed": s("e_seed"), "offer": s("e_offer"), "room": s("e_room"),
                  "light": s("e_light"), "fit": s("e_fit"), "due": s("due"), "placed": s("recruits"),
                  "to2m": float((nn * up * (now["tx"] == i)).sum()), "stems": float((nn * mine).sum()),
                  "dead": {c: s(c) for c in ("deaths",) + CAUSES}}
    years_rows.append(row)
    if (y + 1) % 50 == 0 or (y + 1) in (40, 60):
        bi = names.index("birch")
        mine = (now["tx"] == bi) & (now["n"] > 0)
        d = np.asarray(rates.stem_dbh(jnp.asarray(hh), pe))
        age = y - born
        nb = nn * mine
        tot = nb.sum()
        def q(x, wts, ps=(0.1, 0.5, 0.9)):
            o = np.argsort(x[wts > 0]); xs, ws = x[wts > 0][o], wts[wts > 0][o]
            c = np.cumsum(ws) / ws.sum() if ws.sum() else ws
            return [round(float(xs[np.searchsorted(c, p)]), 1) for p in ps] if ws.sum() else None
        big = nb * (d >= 7)
        birch_rows.append({"y": y + 1, "stems_ha": round(float(tot) / area_ha, 1), "stems_7cm_ha": round(float(big.sum()) / area_ha, 1),
                           "ba_ha": round(float((nb * np.pi * (d / 200) ** 2).sum()) / area_ha, 2),
                           "d_q": q(d, nb), "d_q_7cm": q(d, big), "age_q_7cm": q(age, big), "age_max_7cm": round(float(np.nanmax(np.where(big > 0, age, np.nan))), 0) if big.sum() else None,
                           "share_7cm_born_after_100": round(float((big * (born > 100)).sum() / max(big.sum(), 1e-9)), 3)})
        print(json.dumps(birch_rows[-1]), flush=True)
    prev = now
json.dump({"seed": seed, "bounds": bounds, "start": START, "years": YEARS, "area_ha": area_ha, "planted": planted, "taxa": W,
           "max_age_birch_library": float(np.asarray(P["max_age"])[names.index("birch")]) if "max_age" in P else None,
           "years_rows": years_rows, "birch": birch_rows}, open(out_path, "w"))
print("done", out_path, flush=True)
