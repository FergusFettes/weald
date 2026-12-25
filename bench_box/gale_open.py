"""How often gales alone open a whole stand of 900 m2: 64 stands, years 200 to 900, basal area before and after each 5 years, at three places. args: seed
Same stands as oak_open.py:
args: seed   env CLEAR=storm|300|150 (years between clearings of a stand)  DROP=beech,ash  OAK=full (no brake for oak on poor ground)  YEW=elm (yew braked as elm)"""
import json, os, sys, time
import numpy as np
import jax.numpy as jnp
from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.taxa.library import load
sys.path.insert(0, os.path.expanduser("src"))
from wold.engine import storm

seed, Y, K, C, CLEAR = int(sys.argv[1]), 900, 8, 5, os.environ.get("CLEAR", "storm")
CROP = {"oak": 13, "hazel": 7, "pine": 77, "birch": 36000, "beech": 110, "ash": 430, "lime": 40, "elm": 2325}
lib = load("british15"); lib = lib.subset([n for n in lib.names if n not in {"rowan", *os.environ.get("DROP", "").split(",")}]); T = list(lib.names)
crop = rates.counted_crop(T, lib.arrays(("seed_m2",))["seed_m2"]); crop = np.array([CROP.get(t, c) for t, c in zip(T, crop)], float)
if os.environ.get("OAK") == "full": rates.SOIL_FOOD["oak"] = "NTTTTN"
if os.environ.get("YEW") == "elm": rates.SOIL_FOOD["yew"] = rates.SOIL_FOOD["elm"]
g0 = SyntheticGround.sites([{"t_mean": 9.5, "precip": 750}] * K, patches=K)
sweet = np.random.default_rng([seed, 52]).random((K, K)) < 0.52
G50 = float(storm.fifty_year_gust(np.array([float(os.environ["AT"].split(",")[0])]), np.array([float(os.environ["AT"].split(",")[1])]), np.array([0.0]))[0]); GUSTS = storm.gust(G50, storm.rarity(seed, Y + 1))
now = {"g": "mixed"}
class G:
    grid, classes = g0.grid, g0.classes
    static = staticmethod(g0.static)
    def accept(self, *a): pass
    def forcing(self, years):
        yy = np.asarray(list(years)); s = (len(yy), *self.grid.shape)
        food = {"sweet": np.full((K, K), 3.0), "sour": np.full((K, K), 1.0), "mixed": np.where(sweet, 3.0, 1.0)}[now["g"]]
        out = g0.forcing(years) | {"seed_in": np.broadcast_to(crop / 50, (*s, len(T))).copy(), "soil_food": np.broadcast_to(food[..., None], (*s, C)).copy()}
        return out | {"gust": np.broadcast_to(GUSTS[yy][:, None, None, None], (*s, C)).copy(), "gust_50": np.full((*s, C), G50)}
kw = {"storm": dict(disturbance="storm", disturbance_interval=None)}.get(CLEAR) or dict(disturbance="reset", disturbance_interval=float(CLEAR))
r = runner("bins", G(), lib=lib, seed_rain=0.0, n_bins=10, bin_move="mean", number="whole", growth_budget="light", light_even=True, est_light="score", soil_food=os.environ.get("SOIL", "esc"), dispersal="two_dt", edges="wrapped",
           establishment="counted_seed", seeds_per_tree=(("beech", 300.0), ("elm", 400.0), ("lime", 400.0)),
           mortality=("background_max_age", "slow_growth_forclim", "growth_table", "cold_dieback", "flood_stress"), **kw)
p = dict(r.params) | {"seed_m2": jnp.asarray(crop, r.params["seed_m2"].dtype)}; r.params = p; m = r.model; live = m.live(p); ha = K * K * .09
now["g"] = "sweet"
def ba(st):
    h, n, q, _ = m._elements(st, live); d = np.asarray(rates.stem_dbh(h, q)); x = np.broadcast_to(np.asarray(n), d.shape) * np.pi * (d / 200) ** 2 * (d >= 7)
    return x.reshape(K, K, -1).sum(-1) / .09
st, _, _ = r.run(range(0, 200), seed=seed); b = ba(st); lost = []
for t in range(200, Y, 5):
    st, _, _ = r.run(range(t, t + 5), state=st, seed=seed); a = ba(st); lost.append(np.where(b > 10, 1 - a / np.maximum(b, 1e-9), 0)); b = a
lost = np.array(lost); yrs = K * K * (Y - 200)
print(json.dumps(dict(seed=seed, at=os.environ["AT"], gust50=round(G50, 1), strongest=round(float(GUSTS[200:Y].max()), 1), years_between={f"over {c} %": round(yrs / max((lost > c / 100).sum(), 1)) if (lost > c / 100).any() else f"none in {yrs}" for c in (25, 50, 75, 90)})), flush=True)
