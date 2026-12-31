"""Unthinned trunk area of birch and pine at 100 yr on Rannoch-like ground (orch 3f3510ee), on the 'boxes' preset: 3 x 3 cells of
a hectare, one stand each, edges wrapped; from bare with closed_yearly's outside crop landing each year (pine 77, birch 3,800 a m2);
Rannoch-like synthetic weather 7.0 C, 1,800 mm; wold's Rannoch gusts; DAMS 16 and gyc_share 0.8 for the tree line (a guess, open hill).
ARM: base | cold (5.5 C, 2,200 mm) | poor (Bulletin 124 soil food 1, poor, under soil_food esc) | verypoor (soil food 0) |
crowd (crowd_diameter: Kuehne's diameter brake under crown cover). Reads trunk area, stems past 7 cm, top height, quadratic mean dbh,
one-sided leaf area and light at the floor.
PLACE=lowland (9.8 C, 650 mm, DAMS 10, height uncut, the same gusts, as 98dc1b8's) for oak and beech; START=closed plants 18 m trees to full
crown cover, START=thick 5,000 a ha of 1.3 m. DEATHS=growth_table adds deaths by name, ALSO and RATES are JSON (settings outside the preset;
rates constants by name). LOST=1 steps year by year and adds the trunk area of all stems and of those dead so far.
args: kind(pine|birch|oak|beech) end(low|high) seed   env ARM PLACE START DEATHS ALSO RATES READ=40,60,80,100 GUSTS=<npz>"""
import json, os, sys, time
import numpy as np
from weald.bench.common import make, recipe, taxa
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
import jax.numpy as jnp
from weald.run.boxes import REP, boxes

kind, end, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
ARM = os.environ.get("ARM", "base")
READ = tuple(int(x) for x in os.environ.get("READ", "40,60,80,100").split(","))
M = 3
PLACE, START = os.environ.get("PLACE", "rannoch"), os.environ.get("START", "bare")
if PLACE not in ("rannoch", "lowland") or START not in ("bare", "closed", "thick"):
    raise ValueError(f"no such place or start: {PLACE} {START}")
LOW = PLACE == "lowland"
site = {"t_mean": 9.8, "t_amp": 6.5, "precip": 650.0} if LOW else {"t_mean": 5.5, "t_amp": 5.8, "precip": 2200.0} if ARM == "cold" else {"t_mean": 7.0, "t_amp": 5.8, "precip": 1800.0}
g = SyntheticGround.sites([site] * M, patches=M, cell_m=100.0)
_gz = np.load(os.environ["GUSTS"])
G50, GUSTS = float(_gz["g50_9"]), _gz[f"gust_9_{seed}"]
CROP = {"pine": 77.0, "birch": 3800.0, "oak": 13.0, "beech": 145.0}  # closed_yearly's
FOOD = {"poor": 1.0, "verypoor": 0.0}


def forcing(years, read=g.forcing):
    f = dict(read(years))
    yy = np.asarray(list(years))
    for k, v in list(f.items()):
        if np.ndim(v) >= 4 and np.shape(v)[3] == len(g.classes):
            f[k] = np.ascontiguousarray(np.asarray(v)[:, :, :, [1]])
    sh = np.shape(f["t_cold"])
    f["site_fraction"] = np.ones(sh + (1,))
    f |= {"gust": np.broadcast_to(GUSTS[yy % len(GUSTS)][:, None, None, None], sh + (1,)).copy(), "gust_50": np.full(sh + (1,), G50),
          "dams": np.full(sh, 10.0 if LOW else 16.0), "gyc_share": np.full(sh, 1.0 if LOW else 0.8), "seed_in": np.full(sh + (1,), CROP[kind])}
    return f | ({"soil_food": np.full(sh + (1,), FOOD[ARM])} if ARM in FOOD else {})


g2 = type("G", (), {"pet_form": g.pet_form, "grid": g.grid, "classes": (g.classes[1],), "static": g.static,
                    "forcing": staticmethod(forcing), "accept": staticmethod(lambda *a: None)})()
cfg, name = boxes(young_end=end, seedling_end="hill", bog="none", drought_slopes=g.pet_form,
                  changes=dict(leaf_crown=(), drought_keep=()), edges="wrapped", light_even=True, seed_rain=0.0)
cfg |= {"soil_food": "esc"} if ARM in FOOD else {"crowd_diameter": True} if ARM == "crowd" else {}  # the arm: outside the preset on purpose
cfg |= json.loads(os.environ.get("ALSO", "{}"))  # settings outside the preset on purpose, as JSON
cfg["mortality"] = tuple(cfg["mortality"]) + tuple(x for x in os.environ.get("DEATHS", "").split(",") if x)
for _k, _v in json.loads(os.environ.get("RATES", "{}")).items():  # a rates constant at another value, by name
    if not hasattr(rates, _k):
        raise ValueError(f"no rates.{_k}")
    setattr(rates, _k, _v)
print(name, "arm", ARM, os.environ.get("RATES", ""), os.environ.get("ALSO", ""), os.environ.get("DEATHS", ""), flush=True)
r = make(recipe(REP), g2, lib=taxa([kind]), **cfg)
m = r.model
st = r.init_state(0)
p = m.live(r.params)
if START != "bare":
    h0 = 18.0 if START == "closed" else 1.3
    ca = float(rates.crown_area(jnp.asarray(h0), {k: v[0] for k, v in p.items()}))
    st, _ = r.plant(st, kind, np.full(st["frac"].shape, 900.0 / ca if START == "closed" else 5000 * 0.09), h0, seed=seed, year=0)


def trees(st):
    h, n, q, _ = m._elements(st, p)
    n = np.broadcast_to(np.asarray(n), np.shape(h)) * np.asarray(m.speaks(st["frac"]))[..., None]
    return np.asarray(rates.stem_dbh(h, q)) if "d" not in st else np.asarray(st["d"]), n


def light_use(age):
    """LIGHT_AGE, "times,fall a year,age it is told at": light use set by the stand's age, no fall with height, kept to the source's scale."""
    if "LIGHT_AGE" in os.environ:
        times, k, at = map(float, os.environ["LIGHT_AGE"].split(","))
        one = jnp.ones_like(r.params["h_max"])
        r.params = {**r.params, "gb_scale": one * times * float(np.exp(-k * (age - at))), "gb_fall": one * 0.0}


T0, yr, rows, dead = time.time(), 0, {}, 0.0
for t in READ:
    if "LOST" in os.environ:
        for y in range(yr, t):
            d0, n0 = trees(st)
            light_use(y)
            st, _, _ = r.run(range(y, y + 1), state=st, seed=seed)
            d1, n1 = trees(st)
            gone = np.where(d1 < d0 - 0.5, n0, np.maximum(n0 - n1, 0))  # a slot a seedling took again is a death
            dead += float((gone * np.pi * (d0 / 200) ** 2).sum() / (M * M))
    else:
        if "LIGHT_AGE" in os.environ:
            raise ValueError("LIGHT_AGE needs LOST=1, which steps year by year")
        st, _, _ = r.run(range(yr, t), state=st, seed=seed)
    yr = t
    h, n, q, _ = m._elements(st, p)
    h = np.asarray(h); n = np.broadcast_to(np.asarray(n), h.shape) * np.asarray(m.speaks(st["frac"]))[..., None]
    d = np.asarray(rates.stem_dbh(jnp.asarray(h), q)) if "d" not in st else np.asarray(st["d"])
    big = (d >= 7) * n
    cover = float((n * np.asarray(rates.crown_area(jnp.asarray(h), q))).sum() / (M * M * 1e4))
    tau = np.asarray(m._tau(st, jnp.asarray(h), st["n"], q, m.stand_area(st["frac"]))).sum(-1)
    rows[t] = {"leaf_m2_m2": round(float(tau.mean()) / rates.K_LATT / 2, 2), "floor_light": round(float(np.exp(-tau).mean()), 3), "cover": round(cover, 2), "ba_ha": round(float((big * np.pi * (d / 200) ** 2).sum() / (M * M)), 1), "stems7_ha": round(float(big.sum() / (M * M))),
               "stems_ha": round(float(n.sum() / (M * M))), "top_h": round(float(h[n > 0].max()), 1) if (n > 0).any() else 0.0,
               "qmd": round(float(np.sqrt((big * d ** 2).sum() / max(big.sum(), 1e-9))), 1)}
    if "LOST" in os.environ:
        rows[t] |= {"ba_all": round(float((n * np.pi * (d / 200) ** 2).sum() / (M * M)), 1), "dead_ba": round(dead, 1)}
print(json.dumps({"kind": kind, "end": end, "seed": seed, "arm": ARM, "place": PLACE, "start": START, "deaths": os.environ.get("DEATHS", ""), "rates": os.environ.get("RATES", ""), "at": rows, "seconds": round(time.time() - T0)}), flush=True)
