"""Mixing on the new footing (orch cf0b5ea7): 16 cells of a hectare, edges wrapped, one stand each; Rannoch's native kinds as seed
patches, each cell given one kind (12 kinds in 16 cells, the order fixed). Single trees on 900 m2 patches, entry by seed
(counted_young, entry_cap none, count_once, young_end low | high), gales with the boxes storm spread under wold's Rannoch gusts, palimpsest's
today rules, no deer. Rannoch-like synthetic weather: ELEV 200 (7.0 C, 1,800 mm) | 500 (5.2 C by 0.6 C a 100 m, 2,200 mm); GROUND dry
(wetness 0) | wet (the wet class whole, soil 0.5 m). START bare (each cell a seed clump of its kind at 10 % crown cover) | closed (each
cell's kind at full crown cover). Reads each kind's share of crowns, a ha and over the 16 ha, and the leader's share.
TAKE (one part out, for the kind TAKE_KIND=elm): shade (its shade traits set to oak's) | height (h_max 25, birch's and alder's) |
seed (its young_m2 at its low end, the rest at END) | gales (no storm, all kinds) | crown (elm back on its own crown line; lime's is the default)
DEATHS=growth_table adds deaths by name; ALSO is JSON, settings; RATES is JSON, rates constants by name.
args: end(low|high) seed   env START ELEV GROUND READ=100,200,300 GUSTS=<npz> TAKE TAKE_KIND"""
import json, os, sys, time
import numpy as np
import jax.numpy as jnp
from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.run.boxes import BOXES
from weald.taxa.library import load

end, seed = sys.argv[1], int(sys.argv[2])
START, ELEV, GROUND = os.environ.get("START", "bare"), int(os.environ.get("ELEV", 200)), os.environ.get("GROUND", "dry")
READ = tuple(int(x) for x in os.environ.get("READ", "100,200,300").split(","))
KINDS = ["pine", "birch", "rowan", "aspen", "willow", "alder", "oak", "hazel", "juniper", "holly", "ash", "elm"]  # Scottish natives in british15; no lime, beech, yew
M = 4
site = {"t_mean": 7.0 if ELEV == 200 else 5.2, "t_amp": 5.8, "precip": 1800.0 if ELEV == 200 else 2200.0} | ({"wetness": 1.0, "soil_depth": 0.5} if GROUND == "wet" else {})
g = SyntheticGround.sites([site] * M, patches=M, cell_m=100.0)
CLS = [2 if GROUND == "wet" else 1]
_gz = np.load(os.environ["GUSTS"])
G50, GUSTS = float(_gz["g50_9"]), _gz[f"gust_9_{seed}"]


def forcing(years, read=g.forcing):
    f = dict(read(years))
    yy = np.asarray(list(years))
    for k, v in list(f.items()):
        if np.ndim(v) >= 4 and np.shape(v)[3] == len(g.classes):
            f[k] = np.ascontiguousarray(np.asarray(v)[:, :, :, CLS])
    sh = np.shape(f["t_cold"])
    f["site_fraction"] = np.ones(sh + (1,))
    return f | {"gust": np.broadcast_to(GUSTS[yy % len(GUSTS)][:, None, None, None], sh + (1,)).copy(), "gust_50": np.full(sh + (1,), G50)}


g2 = type("G", (), {"pet_form": g.pet_form, "grid": g.grid, "classes": tuple(g.classes[c] for c in CLS), "static": g.static,
                    "forcing": staticmethod(forcing), "accept": staticmethod(lambda *a: None)})()
TODAY = dict(crowns="crowded", young_light="counted", young_p0=0.05, young_m=10.0, young_k="today",
             mortality=("background_max_age", "slow_growth_forclim", "cold_dieback", "flood_stress", "shade_young"),
             drought_form="line", drought_end="hard", growth_budget="light", light_even=True, drought_slopes=g.pet_form, crown_hazel_cm2=19.0, crown_elm="lime",
             leaf_crown=(("hazel", 16.6),), leaf_stem=BOXES["leaf_stem"], young_hazel_l0=0.026, young_hazel_seed=0.05, drought_keep=("alder",))
TAKE, TK = os.environ.get("TAKE", ""), os.environ.get("TAKE_KIND", "elm")
lib = load("british15").subset(KINDS)
if TAKE in ("shade", "height"):
    lib.taxa = {k: dict(v) for k, v in lib.taxa.items()}
    for tr in (("shade_tol", "kly94", "kla94", "lc", "shade_score", "kligha") if TAKE == "shade" else ("h_max",)):
        lib.taxa[TK][tr] = dict(lib.taxa[TK][tr], value=lib.taxa["oak"][tr]["value"] if TAKE == "shade" else 25.0)
extra = dict(young_m2=((TK, rates.YOUNG_BY_SEED[TK][0]),)) if TAKE == "seed" else {}
TODAY = TODAY | (dict(crown_elm="own") if TAKE == "crown" else {})  # crown: elm back on its own line
TODAY = TODAY | json.loads(os.environ.get("ALSO", "{}"))
if "growth_" in os.environ.get("DEATHS", ""):
    rates.GROWTH_DEATH_AS.setdefault("rowan", "birch")  # A GUESS, this bench only: the table has no row for rowan and refuses it
TODAY["mortality"] = tuple(TODAY["mortality"]) + tuple(x for x in os.environ.get("DEATHS", "").split(",") if x)
for _k, _v in json.loads(os.environ.get("RATES", "{}")).items():
    if not hasattr(rates, _k):
        raise ValueError(f"no rates.{_k}")
    setattr(rates, _k, _v)
r = runner("individuals", g2, lib=lib, patch_m2=900.0, slots=1536, vigour_sd=0.1, dispersal="two_dt",
           support_m=1500.0, edges="wrapped", disturbance="none" if TAKE == "gales" else "storm", **({} if TAKE == "gales" else dict(storm_rule="gales", storm_spread=BOXES["storm_spread"])), **extra, seed_rain=0.0, climate="fixed",
           wet_rule="limits", establishment="counted_young", entry_cap="none", young_end=end, count_once=True, **TODAY)
m = r.model
names = list(r.lib.names)
st = r.init_state(0)
pe0 = {k: np.asarray(v) for k, v in m.live(r.params).items()}
cellkind = [KINDS[i % len(KINDS)] for i in np.random.default_rng(7).permutation(M * M)]
for k in KINDS:
    t = names.index(k)
    q = {a: jnp.asarray(b[t]) for a, b in pe0.items()}
    h = float(min(18.0, 0.8 * float(q["h_max"])))
    ca = float(rates.crown_area(jnp.asarray(h), q))
    want = np.zeros(st["frac"].shape)
    for i, ck in enumerate(cellkind):
        if ck == k:
            want[i // M, i % M] = (0.1 if START == "bare" else 1.0) * 900.0 / ca
    if want.any():
        st, _ = r.plant(st, k, want * (np.asarray(st["frac"]) > 0), h, seed=seed, year=0)
p = m.live(r.params)
T0, yr, rows = time.time(), 0, {}
for t in READ:
    st, _, _ = r.run(range(yr, t), state=st, seed=seed); yr = t
    h, n, q, _ = m._elements(st, p)
    h = np.asarray(h); n = np.broadcast_to(np.asarray(n), h.shape) * np.asarray(m.speaks(st["frac"]))[..., None]
    ca = n * np.asarray(rates.crown_area(jnp.asarray(h), q)) * (h >= 1.3)
    lay = np.asarray(m._tau(st, jnp.asarray(h), st["n"], q, m.stand_area(st["frac"]))).sum(-1)
    tx = np.asarray(st["tx"])
    by = np.stack([(ca * (tx == j)).sum((-1, -2)) for j in range(len(names))], -1)  # (M, M, T) crown m2 a ha
    tot = by.sum(-1, keepdims=True)
    share = by / np.maximum(tot, 1e-9)
    whole = by.sum((0, 1)) / max(float(by.sum()), 1e-9)
    rows[t] = {"cover": round(float(tot.mean() / 1e4), 2), "floor_light": round(float(np.exp(-lay).mean()), 3),
               "whole_share": {k: round(float(v), 3) for k, v in zip(names, whole) if v >= 0.01},
               "kinds_5pct_ha_mean": round(float((share >= 0.05).sum(-1).mean()), 2), "kinds_5pct_whole": int((whole >= 0.05).sum()),
               "leader": names[int(whole.argmax())], "leader_share": round(float(whole.max()), 3),
               "cells_one_kind_80": round(float((share.max(-1) >= 0.8).mean()), 3)}
print(json.dumps({"end": end, "seed": seed, "start": START, "elev": ELEV, "ground": GROUND, "take": TAKE, "deaths": os.environ.get("DEATHS", ""), "rates": os.environ.get("RATES", ""), "at": rows, "seconds": round(time.time() - T0)}), flush=True)
