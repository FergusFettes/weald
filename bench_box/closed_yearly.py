"""Closed stands in yearly weather (shared-reviewer's marks, willow-entry-closed-stands.md section 4): one kind alone on K stands of
900 m2, single trees, growth_mean 10, the drought line at END, climate yearly, wold's storms at the place; from bare ground (today's
entry) or a thick start (5,000 a ha); trunk area and stems from 7 cm at 100 to 300 years, deaths by cause.
args: kind seed   env PLACE=0|1 (Breckland | middle square) WEATHER=yearly|steady END=kind|hard START=bare|thick K=30
ENTRY=candidate (the joined strips' entry, light and young deaths, entry_fit outside; soil_food and the ground layer left out) | today
CROWNS=crowded | counted | today
SLOW=none | mean (slow_mean) | young-kind | young-hard (young_slow FOR shade_young) | both-kind | both-hard (the two together)
The line's slopes are the runs' set, on wold's own index (aet_pet_tm, all months for pine).
Weather: bench-weather-wold.npz (wold-engine; OGL v3, HadUK-Grid; CHELSA v2.1 CC0), 40 years looped whole, the start shifted by seed."""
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

kind, seed = sys.argv[1], int(sys.argv[2])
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
if WEATHER == "steady":
    tas, pr, pet, idx = (np.broadcast_to(a.mean(0), a.shape) for a in (tas, pr, pet, idx))
NY = tas.shape[0]
CROP = {"oak": 13, "pine": 77, "birch": 3800, "beech": 145, "lime": 300}[kind]  # seed a m2 a year from outside, die_fit's counted crops
SHIFT = 13 * seed
DAYS = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
g = SyntheticGround.sites([{}] * K, patches=1)
x, y = (float(v) for v in w["easting_northing"][PLACE])
if os.environ.get("GUSTS"):  # GUSTS=<npz>: wold's gusts saved beforehand, keys g50_<place> and gust_<place>_<seed>
    _gz = np.load(os.environ["GUSTS"]); G50, GUSTS = float(_gz[f"g50_{PLACE}"]), _gz[f"gust_{PLACE}_{seed}"]
else:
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
CAND = dict(establishment="counted_young", seeds_end="low", young_m2=((kind, YOUNG_M2[kind]),), entry_room=0.15, entry_fit="outside",
            young_lump=0.1, observe_light=True, young_light="counted", young_p0=0.0 if YS else 0.05, young_m=10.0, young_k="today",
            mortality=MORT + ("shade_young",) + (("slow_young",) if YS else ()), disturbance="storm+reset", reset_besides_wind=1200,
            young_slow=YS, young_slow_with_shade=bool(YS), slow_mean=SLOW in ("mean", "both-kind", "both-hard"),
            young_shade_light=tuple(float(v) for v in os.environ["YSL"].split(",")) if os.environ.get("YSL") else None)  # YSL=p0,m: the light-demanders' pair  # young_slow FOR shade_young: its deaths set to nought (p0 0), counted growth and door kept
TODAY = dict(mortality=MORT, disturbance="storm", disturbance_interval=None)
PACKAGE = {"1": dict(height_growth="split", open_pace=True, crowd_diameter=True, split_follow=True), "split": dict(height_growth="split"), "open": dict(height_growth="split", open_pace=True),
           "follow": dict(height_growth="split", split_follow=True), "crowd": dict(height_growth="split", crowd_diameter=True),
           "": {}}[os.environ.get("PACKAGE", "")]  # PACKAGE=1: the timber package; split: height_growth split alone
if os.environ.get("FIT"):  # the joint fit's numbers (bench_box/fitset.py)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import fitset; PACKAGE = fitset.apply()
DROP = [x for x in os.environ.get("DROP", "").split(",") if x]  # DROP=follow,open,crowd,split (package pieces) and/or mortality names
for flag, key in (("follow", "split_follow"), ("open", "open_pace"), ("crowd", "crowd_diameter")):
    if flag in DROP:
        PACKAGE = PACKAGE | {key: False}
if "split" in DROP:
    PACKAGE = {k: v for k, v in PACKAGE.items() if k not in ("height_growth", "open_pace", "split_follow")}
MDROP = [x for x in DROP if x not in ("follow", "open", "crowd", "split")]
if MDROP:
    _c = CAND if ENTRY == "candidate" else TODAY
    _c["mortality"] = tuple(x for x in _c["mortality"] if x not in MDROP)
r = runner("individuals", g2, lib=load("british15").subset([kind]), seed_rain=0.0, slots=1536, vigour_sd=0.1, patch_m2=900.0,
           number="whole", growth_budget="light", light_even=True, est_light="score", climate="yearly", growth_mean=10,
           drought_form="line", drought_end=END, drought_slopes="runs", crowns=CROWNS, **(CAND if ENTRY == "candidate" else TODAY), **PACKAGE)
m, A = r.model, g.grid.cell_m ** 2
ha = K * A / 1e4
st = r.init_state(0)
if START.startswith("canopy"):  # START=canopy70: a canopy of 18 m trees planted to cover 70 % of the ground with crowns
    _P = m.live(r.params); _pe = {k: v[0] for k, v in _P.items()}
    _ca = float(rates.crown_area(jnp.asarray(18.0), _pe))
    st, _ = r.plant(st, kind, np.full(st["frac"].shape, float(START[6:]) / 100 * A / _ca), 18.0, seed=seed, year=0)
if START.startswith("patchy"):  # START=patchy70: the same 18 m canopy at full cover on that share of the K stands, none on the rest
    _P = m.live(r.params); _pe = {k: v[0] for k, v in _P.items()}
    _ca = float(rates.crown_area(jnp.asarray(18.0), _pe))
    _on = (np.arange(K) < round(float(START[6:]) / 100 * K)).astype(float).reshape(st["frac"].shape[:2] + (1,) * (st["frac"].ndim - 2))
    st, _ = r.plant(st, kind, np.broadcast_to(_on * A / _ca, st["frac"].shape).copy(), 18.0, seed=seed, year=0)
if START == "thick":
    st, _ = r.plant(st, kind, np.full(st["frac"].shape, 5000.0 * A / 1e4), 1.3, seed=seed, year=0)  # 5,000 a ha
p = m.live(r.params)
out, yr, dead, full, light = {}, 0, {}, {}, {}
READ = tuple(int(x) for x in os.environ.get("READ", "100,150,200,250,300").split(","))
top, young_ha, rec_ha, slow_ha, prev = {}, {}, {}, {}, 0
for t in READ:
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
    big = dd >= 7
    young = (nn > 0) & (dd < 7)
    young_ha[t] = round(float(nn[young].sum() / ha))
    rec_ha[t] = round(float(raw[..., RAW.index("recruits")].sum() / ha / (t - prev)), 1)
    slow_ha[t] = round(float(raw[..., RAW.index("slow")].sum() / ha / (t - prev)), 1)
    prev = t
    top[t] = [round(float(dd[nn > 0].max()), 1) if (nn > 0).any() else 0, round(float(np.asarray(hh).ravel()[np.asarray(nn).ravel() > 0].max()), 1) if (np.asarray(nn) > 0).any() else 0, round(float(nn.sum() / ha))]
    out[t] = (round(float(nn[big].sum() / ha)), round(float((nn[big] * np.pi * (dd[big] / 200) ** 2).sum() / ha), 1))
print(json.dumps({"kind": kind, "seed": seed, "place": ["breckland", "middle"][PLACE], "weather": WEATHER, "entry": ENTRY, "end": END, "start": START, "K": K, "crowns": CROWNS, "slow": SLOW,
                  "at": out, "top_d_h_n": top, "young_1m3_7cm_ha": young_ha, "entries_ha_yr": rec_ha, "slow_deaths_ha_yr": slow_ha, "patches_full": full, "light_13_floor_pct": light, "dead_ha": {k: round(v) for k, v in dead.items()}, "index_mean": round(float(idx.mean()), 3)}), flush=True)
