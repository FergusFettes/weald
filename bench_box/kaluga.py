"""Kaluzhskie Zaseki, 8.8 ha of old Russian broadleaved wood, grown 30 years from its own trees of 1988 (shashkov2022kaluzhskie; librarian's
kaluga-stems.csv): new stems from 5 cm under counted entry, elm's and lime's seeds per young tree over their range. New = stems with entry on
less stems with it off, same draws. 100 stands of 900 m2, trees dealt at random; maples stand as beech without seed, for their shade,
proof against cold. Rain is 1,000 mm for the wood's 635: SyntheticGround spreads it evenly, and the summer drought that makes would kill what stood there.
args: seed elm:lime ...   env HAZEL=0 (leave its 3,734 hazel stems out)  DEATH=pooled|kin (young trees die in shade as counted, shade_light)
BAR=x (ash enters from this floor light)
KEEP=1 (birch and aspen die as counted there, 316 of 402 and 212 of 279 left after 30 years, whatever their growth)
SLOTS=512 (single trees with vigour 0.1 in place of classes)
WAIT=60 (the wood stands that long first, so that small trees wait on its floor; then stems passing 5 cm a year per standing tree)"""
import csv, json, os, sys, time
import numpy as np
import jax.numpy as jnp
from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.taxa.library import load

seed, SETS, K, M = int(sys.argv[1]), [tuple(float(x) for x in a.split(":")) for a in sys.argv[2:]], 10, 1
KIND = {"Tilia cordata": "lime", "Ulmus glabra": "elm", "Fraxinus excelsior": "ash", "Quercus robur": "oak", "Betula": "birch", "Populus tremula": "aspen",
        "Acer platanoides": "beech", "Acer campestre": "beech"}
CROP = {"beech": 0} | {k: float(v) for k, v in (x.split(":") for x in filter(None, os.environ.get("CROPS", "").split(",")))}  # the maples set none; else weald's own counted_crop, or CROPS=lime:40,...
lib = load("british15").subset(["birch", "hazel", "oak", "elm", "lime", "ash", "beech", "aspen"]); T = list(lib.names)
crop = rates.counted_crop(T, lib.arrays(("seed_m2",))["seed_m2"]); crop = np.array([CROP.get(t, c) for t, c in zip(T, crop)], float)
g = SyntheticGround.sites([{"t_mean": 5.5, "t_amp": 13.0, "precip": 1000}] * K, patches=K)
SLOTS = int(os.environ.get("SLOTS", 0))
r = runner(*(("individuals", g) if SLOTS else ("bins", g)), lib=lib, seed_rain=0.0, **({"slots": SLOTS, "patch_m2": 900.0, "vigour_sd": 0.1} if SLOTS else {"n_bins": 10, "bin_move": "mean"}), number="whole", growth_budget="light", light_even=True, est_light="score", dispersal="two_dt", edges="wrapped",
           establishment="counted_seed", seeds_per_tree=(("ash", float(os.environ.get("ASH", 45))), ("elm", 400.0), ("lime", 400.0)), disturbance="none", disturbance_interval=None,
           **({"shade_death": os.environ["DEATH"]} if os.environ.get("DEATH") else {}),
           mortality=(*(("shade_light",) if os.environ.get("DEATH") else ()), "background_max_age", "slow_growth_forclim", "growth_table", "cold_dieback", "flood_stress"))
m, base = r.model, dict(r.params) | {"seed_m2": jnp.asarray(crop, r.params["seed_m2"].dtype)}
for k in ("tcmin_est", "tcmin_surv"):
    base[k] = base[k].at[T.index("beech")].set(-30.0)
if os.environ.get("BAR"): base["est_bar"] = base["est_bar"].at[T.index("ash")].set(float(os.environ["BAR"]))
if os.environ.get("KEEP"):
    for t, left in (("birch", 316 / 402), ("aspen", 212 / 279)):
        rate = -np.log(left) / 30
        for j in range(6): base[f"gd{j}"] = base[f"gd{j}"].at[T.index(t)].set(-np.expm1(-rate))
draw, rows = np.random.default_rng([seed, 1988]), list(csv.DictReader(open(os.environ["KALUGA_STEMS"])))
trees = {t: [] for t in T}
for name, t in KIND.items():
    own = [x for x in rows if x["kind"] == name]; got = []
    for x in own:
        if "-" in x["cm"]: a, b = map(float, x["cm"].split("-")); got += list(draw.uniform(a, b, int(x["live_1988"])))
    lost = sum(int(x["live_1988"]) for x in own if x["cm"] == "not measured"); trees[t] += got + list(draw.choice(got, lost))
if os.environ.get("HAZEL") != "0": trees["hazel"] = list(np.full(3734, 6.0))
r.params = dict(base); live = m.live(r.params); st0 = r.init_state(0); pe = {k: v[:, None] for k, v in live.items()}
if SLOTS:
    tx, hh, dd, nn = (np.zeros((K * K, SLOTS)) for _ in range(4)); used = np.zeros(K * K, int)
    for i, t in enumerate(T):
        gs, _ = m._slope(live, 1.0); span = float(live["h_max"][i]) - rates.H0
        for x in trees[t]:
            q = draw.integers(K * K); j = used[q]; used[q] += 1
            tx[q, j], dd[q, j], nn[q, j], hh[q, j] = i, x, 1, rates.H0 - span * np.expm1(-float(np.broadcast_to(gs, len(T))[i]) * (x - rates.D_REC) / span)
    put = lambda k, v: jnp.asarray(np.array(st0[k])).at[:, :, M].set(jnp.asarray(v.reshape(K, K, SLOTS), st0[k].dtype))  # noqa: E731
    base_d = np.asarray(rates.dbh(jnp.asarray(hh), jnp.asarray(np.asarray(live["h_max"])[tx.astype(int)])))
    st0 = st0 | {"tx": put("tx", tx), "h": put("h", hh), "n": put("n", nn), "d0": put("d0", np.where(nn > 0, dd - base_d, 0.0)), "vig": put("vig", np.where(nn > 0, draw.standard_normal(nn.shape), 0.0))}
    print(json.dumps(dict(fullest_stand=int(used.max()), slots=SLOTS)), flush=True)
else:
    E_, Href = np.asarray(m.d_bins), np.broadcast_to(np.asarray(m._h_ref(pe)), (len(T), 10)); E_ = np.broadcast_to(E_, (len(T), 10))
    n, h, d = (np.array(st0[k]) for k in ("n", "h", "d")); edges = np.asarray(m.d_edges); edges = np.broadcast_to(edges, (len(T), 11))
    for i, t in enumerate(T):
        x = np.array(trees[t]); b = np.clip(np.searchsorted(edges[i], x, "right") - 1, 0, 9); cy, cx = draw.integers(0, K, (2, len(x)))
        cnt, sm = np.zeros((K, K, 10)), np.zeros((K, K, 10)); np.add.at(cnt, (cy, cx, b), 1); np.add.at(sm, (cy, cx, b), x)
        dm = np.where(cnt > 0, sm / np.maximum(cnt, 1), E_[i]); n[:, :, M, i] = cnt; d[:, :, M, i] = dm; h[:, :, M, i] = np.interp(np.log(dm), np.log(E_[i]), Href[i])
    st0 = st0 | {"n": jnp.asarray(n, st0["n"].dtype), "h": jnp.asarray(h, st0["h"].dtype), "d": jnp.asarray(d, st0["d"].dtype)}


def dbh_of(st):
    h, _, q, _ = m._elements(st, live)
    return np.asarray(rates.stem_dbh(h, q)) if SLOTS else np.asarray(st["d"])


def count(st, lo=5.0):
    D = dbh_of(st); N = np.asarray(st["n"]) * (D >= lo); B = N * np.pi * (D / 200) ** 2
    if SLOTS:
        t = np.asarray(st["tx"]); return np.array([N[t == i].sum() for i in range(len(T))]) * 8.8 / 9, np.array([B[t == i].sum() for i in range(len(T))]) / 9
    return N.sum((0, 1, 2, 4)) * 8.8 / 9, B.sum((0, 1, 2, 4)) / 9


def grow(p):
    r.params = p; st, _, _ = r.run(range(0, 30), state=st0, seed=seed); return (*count(st), count(st, 0.0)[0])


print(json.dumps(dict(crops={t: float(c) for t, c in zip(T, crop)})), flush=True)
if os.environ.get("WAIT"):
    W = int(os.environ["WAIT"])
    for e, l in SETS:
        per = np.array(base["seeds_per"]); per[T.index("elm")], per[T.index("lime")] = e, l
        on = base | {"seeds_per": jnp.asarray(per, base["seeds_per"].dtype)}; r.params = on; st, _, _ = r.run(range(0, W), state=st0, seed=seed)
        small = dbh_of(st) < 5.0; bare = st | {"n": jnp.where(small, 0.0, st["n"]).astype(st["n"].dtype)}
        a, _ = count(st); up, _, _ = r.run(range(W, W + 30), state=st, seed=seed); r.params = on | {"est_max": 0 * on["est_max"] + 1e-12}
        no, _, _ = r.run(range(W, W + 30), state=bare, seed=seed); b, c = count(up)[0], count(no)[0]
        print(json.dumps(dict(seed=seed, elm=e, lime=l, wait=W, bar=os.environ.get("BAR", ""), hazel=os.environ.get("HAZEL", "1"), standing={t: round(x) for t, x in zip(T, a)}, passed={t: round(x) for t, x in zip(T, b - c)},
                              per_tree_year={t: round(float(y / 30 / x), 4) for t, x, y in zip(T, (a + b) / 2, b - c) if x > 30})), flush=True)
    sys.exit()
a, b = count(st0); off, bo, off0 = grow(base | {"est_max": 0 * base["est_max"] + 1e-12})
print(json.dumps(dict(seed=seed, bars={t: round(float(x), 3) for t, x in zip(T, base["est_bar"])}, start={t: [round(x), round(y, 1)] for t, x, y in zip(T, a, b)}, old_after_30={t: [round(x), round(y, 1)] for t, x, y in zip(T, off, bo)})), flush=True)
for e, l in SETS:
    t0, per = time.time(), np.array(base["seeds_per"]); per[T.index("elm")], per[T.index("lime")] = e, l
    on, _, on0 = grow(base | {"seeds_per": jnp.asarray(per, base["seeds_per"].dtype)})
    print(json.dumps(dict(seed=seed, elm=e, lime=l, hazel=os.environ.get("HAZEL", "1"), s=round(time.time() - t0), keep=os.environ.get("KEEP", ""), death=os.environ.get("DEATH", ""), bar=os.environ.get("BAR", ""), new={t: round(x) for t, x in zip(T, on - off)}, new_any_size={t: round(x) for t, x in zip(T, on0 - off0)})), flush=True)
