"""Beech up a hill (orch, 25 Dec): a birch wood standing (5,000 a ha from 1.3 m), 20 beech a ha of 20 m planted in it at year 0 and
no seed from outside; Breckland's yearly weather cooled 0.6 C a 100 m (HadUK-Grid OGL v3; CHELSA CC0, wold's bench weather);
candidate's entry, crowded crowns, single trees, hard drought end, runs' slopes. Beech's young and trunk area by kind at 100 to 300 years.
args: up_m seed   env BC=off|gentle|steep K=30"""
import json, os, sys
import numpy as np
import jax.numpy as jnp
from weald.bench.common import runner
from weald.core.model import RAW
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.processes.registry import get
from weald.run.national import _crowded
from weald.taxa.library import load

UP, seed = float(sys.argv[1]), int(sys.argv[2])
kind, KINDS = "beech", ["beech", "birch"]
BC = os.environ.get("BC", "off"); assert BC in ("off", "gentle", "steep"), BC
os.environ.setdefault("ENTRY", "candidate")
PLACE, WEATHER, ENTRY = int(os.environ.get("PLACE", 0)), os.environ.get("WEATHER", "yearly"), os.environ.get("ENTRY")
END, START, K = os.environ.get("END", "hard"), os.environ.get("START", "bare"), int(os.environ.get("K", 30))
CROWNS = os.environ.get("CROWNS", "crowded")
SLOW = os.environ.get("SLOW", "none")
assert SLOW in ("none", "mean", "young-kind", "young-hard", "both-kind", "both-hard"), SLOW
YS = SLOW.split("-")[1] if "-" in SLOW else None
if ENTRY not in ("candidate", "today"):
    sys.exit("name the entry: ENTRY=candidate | today")
w = np.load(os.path.expanduser("bench-weather-wold.npz"))
idx_key = "aet_pet_tm" + ("_all_months" if kind == "pine" else "")
tas, pr, pet, idx = (np.asarray(w[k][PLACE], float) for k in ("tas", "pr", "pet", idx_key))
tas = tas - 0.6 * UP / 100.0
WET = os.environ.get("WET") == "1"  # no water shortage on the hill: the drought index at 1, the wet end of any place
if WET:
    idx = np.ones_like(idx)
if WEATHER == "steady":
    tas, pr, pet, idx = (np.broadcast_to(a.mean(0), a.shape) for a in (tas, pr, pet, idx))
NY = tas.shape[0]
CROP = 0.0  # seed a m2 a year from outside, die_fit's counted crops
SHIFT = 13 * seed
DAYS = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
g = SyntheticGround.sites([{}] * K, patches=1)
x, y = (float(v) for v in w["easting_northing"][PLACE])
sys.path.insert(0, os.path.expanduser("src"))
from wold.engine import storm  # noqa: E402
G50 = float(storm.fifty_year_gust(np.array([x]), np.array([y]), np.array([0.0]))[0])
GUSTS = storm.gust(G50, storm.rarity(seed, 400))


def forcing(years, read=g.forcing):
    f = dict(read(years))
    yy = np.asarray(list(years))
    i = (yy + SHIFT) % NY
    sh = np.shape(f["t_cold"])  # (Y, ny, nx)
    C = np.shape(f["aet_pet_tm"])[-1]
    month = lambda a: np.broadcast_to(a[i][:, None, None, :], sh + (12,)).copy()  # noqa: E731
    t = tas[i]
    f |= {"seed_in": np.full((len(yy), *g.grid.shape, 1), float(CROP)), "tas": month(tas), "pr": month(pr), "pet": month(pet),
          "t_cold": np.broadcast_to(t.min(-1)[:, None, None], sh).copy(), "t_warm": np.broadcast_to(t.max(-1)[:, None, None], sh).copy(),
          "gdd5": np.broadcast_to((np.maximum(t - 5.0, 0) * DAYS).sum(-1)[:, None, None], sh).copy(),
          "aet_pet_tm": np.broadcast_to(idx[i][:, None, None, None], sh + (C,)).copy(),
          "gust": np.broadcast_to(GUSTS[yy % len(GUSTS)][:, None, None, None], sh + (C,)).copy(), "gust_50": np.full(sh + (C,), G50)}
    return f


g2 = type("G", (), {"pet_form": "runs", "grid": g.grid, "classes": g.classes, "static": g.static, "forcing": staticmethod(forcing), "accept": staticmethod(lambda *a: None)})()
MORT = ("background_max_age", "slow_growth_forclim", "growth_table", "cold_dieback", "flood_stress")
YOUNG_M2 = {"birch": 0.38, "pine": 0.19, "oak": 0.002, "beech": 0.3, "lime": 0.05}  # the strips' (arm-*-usual-1536.json)
CAND = dict(establishment="counted_young", seeds_end="low", young_m2=tuple((k, YOUNG_M2[k]) for k in KINDS), entry_room=0.15, entry_fit="outside",
            young_lump=0.1, observe_light=True, young_light="counted", young_p0=0.0 if YS else 0.05, young_m=10.0, young_k="today",
            mortality=MORT + ("shade_young",) + (("slow_young",) if YS else ()), disturbance="storm+reset", reset_besides_wind=1200,
            young_slow=YS, young_slow_with_shade=bool(YS), slow_mean=SLOW in ("mean", "both-kind", "both-hard"))  # young_slow FOR shade_young: its deaths set to nought (p0 0), counted growth and door kept
TODAY = dict(mortality=MORT, disturbance="storm", disturbance_interval=None)
r = runner("individuals", g2, lib=load("british15").subset(KINDS), beech_cold=None if BC == "off" else BC, seed_rain=0.0, slots=1536, vigour_sd=0.1, patch_m2=900.0,
           number="whole", growth_budget="light", light_even=True, est_light="score", climate="yearly", growth_mean=10,
           drought_form="line", drought_end=END, drought_slopes="runs", crowns=CROWNS, **(CAND if ENTRY == "candidate" else TODAY))
m, A = r.model, g.grid.cell_m ** 2
ha = K * A / 1e4
st = r.init_state(0)
st, _ = r.plant(st, "birch", np.full(st["frac"].shape, 5000.0 * A / 1e4), 1.3, seed=seed, year=0)
st, _ = r.plant(st, "beech", np.full(st["frac"].shape, 20.0 * A / 1e4), 20.0, seed=seed + 100, year=0)
p = m.live(r.params)
out, yr, dead, full, light, young = {}, 0, {}, {}, {}, {}
for t in (100, 150, 200, 250, 300):
    st, raw, _ = r.run(range(yr, t), state=st, seed=seed); yr = t
    raw = np.asarray(raw)
    for c in ("age", "slow", "cold", "flood", "drought", "felled"):
        dead[c] = dead.get(c, 0.0) + float(raw[..., RAW.index(c)].sum() / ha)
    hh, nn, q, _ = m._elements(st, p)
    dd = np.asarray(rates.stem_dbh(hh, q)).ravel(); nn = np.broadcast_to(np.asarray(nn), np.shape(rates.stem_dbh(hh, q))).ravel()
    c = np.asarray(_crowded(st["n"], st["frac"], m.treeless)); full[t] = round(float(c[0] / c[1]), 4) if c[1] else None
    h_, n_, pe_, _ = m._elements(st, p)
    occ = np.asarray(st["frac"]) > 0
    lm, fl = get("light", "layered_beer_lambert").fn(m._tau(st, h_, n_, pe_, jnp.asarray(np.asarray(st["frac"]) * A)))
    at13 = np.asarray(lm[..., int(rates.layer_of(jnp.asarray(1.3)))])
    light[t] = [round(float(np.median(at13[occ])) * 100, 2), round(float(np.median(np.asarray(fl)[occ])) * 100, 2)]  # % at 1.3 m, on the floor
    tx = np.broadcast_to(np.asarray(st["tx"]), np.shape(rates.stem_dbh(hh, q))).ravel()
    out[t], young[t] = {}, round(float(nn[(tx == 0) & (dd < 7)].sum() / ha))  # beech stems from 1.3 m to 7 cm a ha
    for j, k in enumerate(KINDS):
        big = (dd >= 7) & (tx == j)
        out[t][k] = (round(float(nn[big].sum() / ha)), round(float((nn[big] * np.pi * (dd[big] / 200) ** 2).sum() / ha), 1))
print(json.dumps({"up_m": UP, "bc": BC, "wet": WET, "gdd": round(float(np.asarray(r.model._gdd({"tas": jnp.asarray(tas)})).mean())), "young_beech_ha": young, "seed": seed, "place": ["breckland", "middle"][PLACE], "weather": WEATHER, "entry": ENTRY, "end": END, "start": START, "K": K, "crowns": CROWNS, "slow": SLOW,
                  "at": out, "patches_full": full, "light_13_floor_pct": light, "dead_ha": {k: round(v) for k, v in dead.items()}, "index_mean": round(float(idx.mean()), 3)}), flush=True)
