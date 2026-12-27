"""Does oak hold where ground is cleared, on sour, sweet and mixed ground? 8 x 8 cells of 30 m, seed passing between, 900 years.
args: seed   env CLEAR=storm|300|150 (years between clearings of a stand)  DROP=beech,ash  OAK=full (no brake for oak on poor ground)  YEW=elm (yew braked as elm)  SOIL=esc|measured  SPROUT=hazel|all (dying stems come back from the base)
FIRST=1 (300 years of hazel, birch, pine, willow, aspen and juniper alone, hazel's outside seed whole, before the rest arrive)
HALF=375 (a stand loses 40 to 60 % of its crowns at once, tallest first, once in so many years, beside CLEAR)"""
import json, os, sys, time
import numpy as np
import jax.numpy as jnp
from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.taxa.library import load
sys.path.insert(0, os.environ["WOLD_SRC"])
from wold.engine import storm

seed, Y, K, C, CLEAR = int(sys.argv[1]), 900, 8, 5, os.environ.get("CLEAR", "storm")
CROP = {k: float(v) for k, v in (x.split(":") for x in filter(None, os.environ.get("CROPS", "").split(",")))} | ({"oak": float(os.environ["OAKCROP"])} if os.environ.get("OAKCROP") else {})  # weald's own counted_crop unless told
lib = load("british15"); lib = lib.subset([n for n in lib.names if n not in {"rowan", *os.environ.get("DROP", "").split(",")}]); T = list(lib.names)
crop = rates.counted_crop(T, lib.arrays(("seed_m2",))["seed_m2"]); crop = np.array([CROP.get(t, c) for t, c in zip(T, crop)], float)
if os.environ.get("OAK") == "full": rates.SOIL_FOOD["oak"] = "NTTTTN"
if os.environ.get("YEW") == "elm": rates.SOIL_FOOD["yew"] = rates.SOIL_FOOD["elm"]
g0 = SyntheticGround.sites([{"t_mean": 9.5, "precip": 750}] * K, patches=K)
sweet = np.random.default_rng([seed, 52]).random((K, K)) < 0.52
G50 = float(storm.fifty_year_gust(np.array([585000.]), np.array([290000.]), np.array([0.0]))[0]); GUSTS = storm.gust(G50, storm.rarity(seed, Y + 1))
now = {"g": "mixed"}
class G:
    grid, classes = g0.grid, g0.classes
    static = staticmethod(g0.static)
    def accept(self, *a): pass
    def forcing(self, years):
        yy = np.asarray(list(years)); s = (len(yy), *self.grid.shape)
        food = {"sweet": np.full((K, K), 3.0), "sour": np.full((K, K), 1.0), "mixed": np.where(sweet, 3.0, 1.0)}[now["g"]]
        out = g0.forcing(years) | {"seed_in": np.broadcast_to(crop / 50, (*s, len(T))).copy(), "soil_food": np.broadcast_to(food[..., None], (*s, C)).copy()}
        if os.environ.get("FIRST"):
            early = (yy < 300)[:, None, None, None]; pio = np.isin(T, ["hazel", "birch", "pine", "willow", "aspen", "juniper"])
            out["seed_in"] = np.where(early, out["seed_in"] * pio * np.where(np.array(T) == "hazel", 50.0, 1.0), out["seed_in"])
        return out | {"gust": np.broadcast_to(GUSTS[yy][:, None, None, None], (*s, C)).copy(), "gust_50": np.full((*s, C), G50)}
TODAY = os.environ.get("ENTRY") == "today"  # today's entry (forclim1994_seeded), the one the growth and death numbers were fitted under
if TODAY: crop = np.asarray(lib.arrays(("seed_m2",))["seed_m2"], float)
GIVEN = tuple((k.lower(), float(os.environ[k])) for k in ("BEECH", "ASH", "ELM", "LIME") if os.environ.get(k))  # elm, lime, ash have none of their own in the table
kw = {"storm": dict(disturbance="storm", disturbance_interval=None)}.get(CLEAR) or dict(disturbance="reset", disturbance_interval=float(CLEAR))
SLOTS = int(os.environ.get("SLOTS", 0))  # single trees with vigour 0.1 in place of classes
r = runner(*(("individuals" if SLOTS else "bins"), G()), lib=lib, seed_rain=0.0, **({"slots": SLOTS, "patch_m2": 900.0, "vigour_sd": 0.1} if SLOTS else {"n_bins": 10, "bin_move": "mean"}), number="whole", growth_budget="light", light_even=True, est_light="score", soil_food=os.environ.get("SOIL", "esc"), dispersal="two_dt", edges="wrapped", **({"resprout": "stump", "sprout_taxa": () if os.environ["SPROUT"] == "all" else (os.environ["SPROUT"],)} if os.environ.get("SPROUT") else {}),
           **({"establishment": "forclim1994_seeded"} if TODAY else {"establishment": "counted_seed", "seeds_per_tree": GIVEN}),
           mortality=("background_max_age", "slow_growth_forclim", "growth_table", "cold_dieback", "flood_stress"), **kw)
p = dict(r.params) | {"seed_m2": jnp.asarray(crop, r.params["seed_m2"].dtype)}
for a in filter(None, os.environ.get("BARS", "").split(",")):  # BARS=ash:0.3 : the floor light a kind enters from
    p["est_bar"] = p["est_bar"].at[T.index(a.split(":")[0])].set(float(a.split(":")[1]))
r.params = p; m = r.model; live = m.live(p); ha = K * K * .09
HALF, draw = float(os.environ.get("HALF", 0)), np.random.default_rng([seed, 375])
def halve(st):
    """Each stand with chance 5 in HALF: its tallest elements go until 40 to 60 % of its crowns are gone."""
    h, n, q, _ = m._elements(st, live); N = np.array(st["n"]); c = np.broadcast_to(np.asarray(n * rates.crown_area(h, q)), N.shape); H = np.broadcast_to(np.asarray(h), N.shape)
    for i, j in zip(*np.nonzero(draw.random((K, K)) < 5 / HALF)):
        cc, want = c[i, j].ravel(), draw.uniform(.4, .6) * c[i, j].sum(); order = np.argsort(-H[i, j].ravel()); before = np.cumsum(cc[order]) - cc[order]
        keep = np.ones(cc.size); keep[order] = 1 - np.clip((want - before) / np.maximum(cc[order], 1e-12), 0, 1); left = N[i, j] * keep.reshape(N[i, j].shape)
        N[i, j] = np.floor(left + draw.random(left.shape))
    return st | {"n": jnp.asarray(N, st["n"].dtype)}
print(json.dumps(dict(crops={t: float(c) for t, c in zip(T, crop)}, seeds_a_tree=None if TODAY else dict(zip(T, rates.seeds_per_tree(T, GIVEN).tolist())))), flush=True)
for gr in ("sour", "sweet", "mixed"):
    t0, now["g"], st, at, out = time.time(), gr, None, 0, {}
    for t in range(100, Y + 1, 100):
        while at < t:
            to = min(at + 5, t) if HALF else t
            st, _, _ = r.run(range(at, to), state=st, seed=seed); at = to
            if HALF: st = halve(st)
        h, n, q, _ = m._elements(st, live); d = np.asarray(rates.stem_dbh(h, q)); n = np.broadcast_to(np.asarray(n), d.shape)
        c = np.asarray(m._per_taxon(st, h * 0 + jnp.asarray(n, h.dtype) * rates.crown_area(h, q))); c = c.reshape(K, K, -1, len(T)).sum(2); big = d >= 7
        share = lambda w: {k: round(float(v), 3) for k, v in zip(T, c[w].sum(0) / c[w].sum()) if v >= .005}
        out[t] = dict(ba=round(float((n[big] * np.pi * (d[big] / 200) ** 2).sum() / ha), 1), stems=round(float(n[big].sum() / ha)), share=share(np.ones((K, K), bool)))
        if gr == "mixed": out[t] |= dict(on_sour=share(~sweet), on_sweet=share(sweet))
    print(json.dumps(dict(seed=seed, ground=gr, clear=CLEAR, entry="today" if TODAY else "counted", slots=SLOTS, oakcrop=os.environ.get("OAKCROP", "13"), ash=os.environ.get("ASH", ""), elm=os.environ.get("ELM", ""), lime=os.environ.get("LIME", ""), bars=os.environ.get("BARS", ""), oak=os.environ.get("OAK", ""), yew=os.environ.get("YEW", ""), woods=os.environ.get("DROP", "") and "early" or "all", s=round(time.time() - t0), at=out)), flush=True)
