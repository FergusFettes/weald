"""Stands a cell (orch 0d86110d): M x M cells of a hectare, each parted into N equal stands, grown in palimpsest's way (bins, 10,
mean move; its 'today' rules, palimpsest trees.py TODAY at 85b2f1d; seed by two_dt over REACH 1500 m, edges wrapped; no seed from
outside) under wold's gusts and the gales rule, no reset. Starts closed: 18 m trees to full crown cover on every stand (the mix a
third of the cover each of pine, birch and oak). Seed is the only thing a cell's stands share: each cell's crop is pooled and lands
evenly a m2 on its stands; light stays in its stand, shelter comes from the eight cells around.
args: kind(pine|birch|oak|mix) seed   env BIRDS=off|low|high (weald's bird_carry: jays) N=1|4|9|16 M=4 READ=50,100,150,200 PLACE=0 GUSTS=<npz, keys g50_<place>, gust_<place>_<seed>>
Weather: BENCH_WEATHER=<npz> as closed_yearly (wold-engine; OGL v3, HadUK-Grid; CHELSA v2.1 CC0), looped, start shifted by seed."""
import json, os, sys, time
import numpy as np
import jax.numpy as jnp
from weald.bench.common import runner
from weald.core.model import RAW
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.processes.registry import get
from weald.taxa.library import load

kind, seed = sys.argv[1], int(sys.argv[2])
N, M, PLACE = int(os.environ.get("N", 1)), int(os.environ.get("M", 4)), int(os.environ.get("PLACE", 0))
READ = tuple(int(x) for x in os.environ.get("READ", "50,100,150,200").split(","))
KINDS = ["pine", "birch", "oak"] if kind == "mix" else [kind]
w = np.load(os.environ["BENCH_WEATHER"])
idx_key = "aet_pet_tm" + ("_all_months" if kind == "pine" else "")  # one index a run: the mix takes the broadleaves'
tas, pr, pet, idx = (np.asarray(w[k][PLACE], float) for k in ("tas", "pr", "pet", idx_key))
NY, SHIFT = tas.shape[0], 13 * seed
DAYS = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
_gz = np.load(os.environ["GUSTS"])
GPLACE = int(os.environ.get("GPLACE", PLACE))  # whose gusts: 9 is Rannoch (wold storm at 253270, 749202, hill lift 0: 41.5 m/s in 50 yr)
G50, GUSTS = float(_gz[f"g50_{GPLACE}"]), _gz[f"gust_{GPLACE}_{seed}"]
g = SyntheticGround.sites([{}] * M, patches=M, cell_m=100.0)
ONE = [1] * N
CROP = {"oak": 13, "pine": 77, "birch": 3800}  # seed a m2 a year, closed_yearly's (die_fit's counted crops)  # the moist class, parted into N


def forcing(years, read=g.forcing):
    f = dict(read(years))
    yy = np.asarray(list(years))
    i = (yy + SHIFT) % NY
    sh = np.shape(f["t_cold"])
    for k, v in list(f.items()):
        if np.ndim(v) >= 4 and np.shape(v)[3] == len(g.classes):
            f[k] = np.ascontiguousarray(np.asarray(v)[:, :, :, ONE])
    f["site_fraction"] = np.full(sh + (N,), 1.0 / N)
    month = lambda a: np.broadcast_to(a[i][:, None, None, :], sh + (12,)).copy()  # noqa: E731
    t = tas[i]
    if os.environ.get("START") == "bare":
        f["seed_in"] = np.broadcast_to(np.asarray([CROP[k] for k in KINDS], float), sh + (len(KINDS),)).copy()
    f |= {"tas": month(tas), "pr": month(pr), "pet": month(pet),
          "t_cold": np.broadcast_to(t.min(-1)[:, None, None], sh).copy(), "t_warm": np.broadcast_to(t.max(-1)[:, None, None], sh).copy(),
          "gdd5": np.broadcast_to((np.maximum(t - 5.0, 0) * DAYS).sum(-1)[:, None, None], sh).copy(),
          "aet_pet_tm": np.broadcast_to(idx[i][:, None, None, None], sh + (N,)).copy(),
          "gust": np.broadcast_to(GUSTS[yy % len(GUSTS)][:, None, None, None], sh + (N,)).copy(), "gust_50": np.full(sh + (N,), G50)}
    return f


g2 = type("G", (), {"pet_form": "runs", "grid": g.grid, "classes": tuple(g.classes[1] for _ in ONE), "static": g.static,
                    "forcing": staticmethod(forcing), "accept": staticmethod(lambda *a: None)})()
TODAY = dict(crowns="crowded", crown_elm="own", young_light="counted", young_p0=0.05,
             young_m=10.0, young_k="today",
             mortality=("background_max_age", "slow_growth_forclim", "cold_dieback", "flood_stress", "shade_young"),
             drought_form="line", drought_end="hard", growth_budget="light", light_even=True, drought_slopes="runs")
REP = os.environ.get("REP", "bins")  # bins (palimpsest's) | individuals (closed_yearly's: 900 m2 patches, 1,536 slots, vigour_sd 0.1)
SHAPE = (dict(n_bins=10, bin_move="mean") if not os.environ.get("BINS") else dict(n_bins=int(os.environ["BINS"].split(",")[0]), **({"bin_move": os.environ["BINS"].split(",")[1]} if "," in os.environ["BINS"] else {}))) if REP == "bins" else dict(patch_m2=900.0, slots=1536, vigour_sd=0.1)
r = runner(REP, g2, lib=load("british15").subset(KINDS), **SHAPE, dispersal="two_dt", support_m=1500.0 if os.environ.get("BIRDS", "off") == "off" else 4100.0,  # rooks hop to 4 km
          
           edges="wrapped", bird_carry=os.environ.get("BIRDS", "off"), disturbance="storm", storm_rule=os.environ.get("RULE", "gales"), storm_spread=float(os.environ.get("SPREAD", 0)), seed_rain=0.0, climate="yearly", **TODAY,
           **({} if os.environ.get("ENTRY", "today") == "today" else dict(establishment="counted_young", entry_cap="none", young_end=os.environ["ENTRY"], count_once=True)))  # ENTRY=low|high: entry by seed
m, A = r.model, 1e4
st = r.init_state(0)
pe0 = {k: np.asarray(v) for k, v in m.live(r.params).items()}
START = os.environ.get("START", "closed")  # closed (planted 18 m canopy) | bare (nothing standing; closed_yearly's outside crop each year)
for t, k in enumerate(r.lib.names if START == "closed" else ()):
    ca = float(rates.crown_area(jnp.asarray(18.0), {a: jnp.asarray(b[t]) for a, b in pe0.items()}))
    on = 900.0 if REP == "individuals" else A / N  # single trees stand on the patch, which speaks for the stand
    st, _ = r.plant(st, k, np.full(st["frac"].shape, on / ca / len(KINDS)), 18.0, seed=seed, year=0)
p = m.live(r.params)
T0, yr, rows = time.time(), 0, {}
CAUSES = ("age", "slow", "cold", "flood", "drought", "felled")
for t in READ:
    y0 = yr
    st, raw, _ = r.run(range(yr, t), state=st, seed=seed); yr = t
    if r.slot_cap_hit:
        raise RuntimeError("stand reached slot capacity")
    raw = np.asarray(raw)
    per = lambda c: float(raw[..., RAW.index(c)].sum() / (M * M) / (t - y0))  # noqa: E731
    died = {c: round(per(c), 2) for c in CAUSES} | {"other": round(per("deaths") - sum(per(c) for c in CAUSES), 2), "all": round(per("deaths"), 2)}
    h, n, q, _ = m._elements(st, p)
    h, n = np.asarray(h), np.broadcast_to(np.asarray(n), np.shape(h))
    if REP == "individuals":  # a patch's stems, times the ground it speaks for
        n = n * np.asarray(m.speaks(st["frac"]))[..., None]
    d = np.asarray(rates.stem_dbh(jnp.asarray(h), q))
    young = ((d < 7) & (n > 0) & (h >= 1.3)) * n
    big = (d >= 7) * n
    ba = big * np.pi * (d / 200) ** 2  # m2 a stand, (M, M, N, T, bins) or as _elements gives
    # Individuals have a slot axis in place of the taxon and bin axes.
    cell_ba = np.asarray(m._per_taxon(st, jnp.asarray(ba))).sum(2)
    cell_young = np.asarray(m._per_taxon(st, jnp.asarray(young))).sum(2)
    np.testing.assert_allclose(cell_ba.sum(), ba.sum(), rtol=1e-5)
    np.testing.assert_allclose(cell_young.sum(), young.sum(), rtol=1e-5)
    share = cell_ba / np.maximum(cell_ba.sum(-1, keepdims=True), 1e-9)
    frac = np.asarray(st["frac"]) * A
    lm, _ = get("light", "layered_beer_lambert").fn(m._tau(st, jnp.asarray(h), jnp.asarray(n), q, jnp.asarray(frac)))
    at13 = np.asarray(lm[..., int(rates.layer_of(jnp.asarray(1.3)))]).ravel() * 100
    nb = float(big.sum())
    cover = float((n * np.asarray(rates.crown_area(jnp.asarray(h), q))).sum() / (M * M * A))
    felled = float(raw[..., RAW.index("felled")].sum())
    rows[t] = {"felled_share_yr": round(felled / max(float(n.sum()) + felled, 1e-9) / (t - y0), 4), "crown_cover": round(cover, 2), "d_classes_ha": {f"{lo}-{hi}": round(float((n * ((d >= lo) & (d < hi))).sum() / (M * M))) for lo, hi in ((1, 7), (7, 20), (20, 40), (40, 60), (60, 200))}, "stems7_ha": round(nb / (M * M)), "qmd_cm": round(float(np.sqrt((big * d ** 2).sum() / max(nb, 1e-9))), 1),
               "top_h": round(float(h[n > 0].max()), 1) if (n > 0).any() else 0.0, "stems_all_ha": round(float(n.sum() / (M * M))),
               "dead_ha_yr": died, "entries_ha_yr": round(per("recruits"), 1),
               "young_ha": round(float(young.sum() / (M * M))), "ba_ha": round(float(ba.sum() / (M * M)), 1), "ba_unrounded": float(ba.sum() / (M * M)),
               "light13_p10_50_90": [round(float(x), 1) for x in np.percentile(at13, [10, 50, 90])],
               "light13_open_share": round(float((at13 > 40).mean()), 3),
               "young_by_kind": {k: round(float(cell_young[..., j].mean())) for j, k in enumerate(r.lib.names)},
               "ba_by_kind": {k: round(float(cell_ba[..., j].mean()), 1) for j, k in enumerate(r.lib.names)},
               "cells_one_kind_80": round(float((share.max(-1) >= 0.8).mean()), 3) if len(KINDS) > 1 else None}
print(json.dumps({"rule": r.model.cfg.storm_rule, "kind": kind, "seed": seed, "rep": REP, "gplace": GPLACE, "spread": float(os.environ.get("SPREAD", 0)),  "bins": os.environ.get("BINS", "10,mean"), "entry": os.environ.get("ENTRY", "today"), "start": START, "N": N, "M": M, "birds": os.environ.get("BIRDS", "off"), "place": PLACE, "at": rows, "seconds": round(time.time() - T0)}), flush=True)
