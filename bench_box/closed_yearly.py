"""Closed stands in yearly weather (shared-reviewer's marks, willow-entry-closed-stands.md section 4): one kind alone on K stands of
900 m2, single trees, growth_mean 10, the drought line at END, climate yearly, wold's storms at the place; from bare ground (today's
entry) or a thick start (5,000 a ha); trunk area and stems from 7 cm at 100 to 300 years, deaths by cause.
args: kind seed   env PLACE=0|1 (Breckland | middle square) WEATHER=yearly|steady INDEX=wold|scored END=kind|hard START=bare|thick K=30
Weather: bench-weather-wold.npz (wold-engine; OGL v3, HadUK-Grid; CHELSA v2.1 CC0), 40 years looped whole, the start shifted by seed."""
import json, os, sys
import numpy as np
import jax.numpy as jnp
from weald.bench.common import runner
from weald.core.model import RAW
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.taxa.library import load

kind, seed = sys.argv[1], int(sys.argv[2])
PLACE, WEATHER, INDEX = int(os.environ.get("PLACE", 0)), os.environ.get("WEATHER", "yearly"), os.environ.get("INDEX", "wold")
END, START, K = os.environ.get("END", "hard"), os.environ.get("START", "bare"), int(os.environ.get("K", 30))
w = np.load(os.path.expanduser("bench-weather-wold.npz"))
idx_key = ("aet_pet_tm" if INDEX == "wold" else "aet_pet_tm_as_scored") + ("_all_months" if kind == "pine" else "")
tas, pr, pet, idx = (np.asarray(w[k][PLACE], float) for k in ("tas", "pr", "pet", idx_key))
if WEATHER == "steady":
    tas, pr, pet, idx = (np.broadcast_to(a.mean(0), a.shape) for a in (tas, pr, pet, idx))
NY = tas.shape[0]
CROP = {"oak": 13, "pine": 77, "birch": 3800, "beech": 145}[kind]  # seed a m2 a year from outside, die_fit's counted crops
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


g2 = type("G", (), {"grid": g.grid, "classes": g.classes, "static": g.static, "forcing": staticmethod(forcing), "accept": staticmethod(lambda *a: None)})()
r = runner("individuals", g2, lib=load("british15").subset([kind]), seed_rain=0.0, disturbance_interval=None, slots=1024, vigour_sd=0.1,
           number="whole", growth_budget="light", est_light="score", climate="yearly", growth_mean=10,
           drought_form="line", drought_end=END, disturbance="storm",
           mortality=("background_max_age", "slow_growth_forclim", "growth_table", "cold_dieback", "flood_stress"))
m, A = r.model, g.grid.cell_m ** 2
ha = K * A / 1e4
st = r.init_state(0)
if START == "thick":
    st, _ = r.plant(st, kind, np.full(st["frac"].shape, 0.5), 1.3, seed=seed, year=0)  # 5,000 a ha
p = m.live(r.params)
out, yr, dead = {}, 0, {}
for t in (100, 150, 200, 250, 300):
    st, raw, _ = r.run(range(yr, t), state=st, seed=seed); yr = t
    raw = np.asarray(raw)
    for c in ("age", "slow", "cold", "flood", "drought", "felled"):
        dead[c] = dead.get(c, 0.0) + float(raw[..., RAW.index(c)].sum() / ha)
    hh, nn, q, _ = m._elements(st, p)
    dd = np.asarray(rates.stem_dbh(hh, q)).ravel(); nn = np.broadcast_to(np.asarray(nn), np.shape(rates.stem_dbh(hh, q))).ravel()
    big = dd >= 7
    out[t] = (round(float(nn[big].sum() / ha)), round(float((nn[big] * np.pi * (dd[big] / 200) ** 2).sum() / ha), 1))
print(json.dumps({"kind": kind, "seed": seed, "place": ["breckland", "middle"][PLACE], "weather": WEATHER, "index": INDEX, "end": END, "start": START, "K": K,
                  "at": out, "dead_ha": {k: round(v) for k, v in dead.items()}, "index_mean": round(float(idx.mean()), 3)}), flush=True)
