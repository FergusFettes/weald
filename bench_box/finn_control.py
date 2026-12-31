"""Pine of southern Finland, thirteen years: the three control plots of the thinning trials at Palomäki, Pollari and Vesijako
(Saarinen et al. 2022, Frontiers in Plant Science 13:817792, Tables 1 and 2, CC BY 4.0; means of the three). Planting targets in
2005-06 (1,336 stems a ha, dbh 15.4 +- 4.6 cm, height 14.7 +- 2.6 m, trunk area 27.6 m2/ha, 45-59 years old), grown 13 years without
entry or gales on the 'boxes' preset, read against 2018-19: 1,249 stems, 37.1 m2/ha, height 20.2 m, stem wood 224 -> 380 m3/ha.
Climate: 1,195 degree days over 5 C (Palomäki's value, three-site mean 1,194); the year's swing and rain (650 mm) by hand;
sheltered, flat ground (DAMS 8, height uncut), guesses. Building evidence: it is already read, and sets no number here.
Controls, not untouched: about 30 % of stems were cut in the early 1990s (Saarinen 2021). The trials ran 13, 12 and 12 years, so thirteen
here flatters weald by about 5 %. The stems that died are soft: 87 or 24 a ha by two papers (all four by the librarian).
args: seed   env DEATHS=<more mortality names> ALSO=<json settings outside the preset> RATES=<json rates constants> YEARS=13 FINN_SLOTS=<optional output .npz>"""
import json, os, sys
from statistics import NormalDist
import numpy as np
import jax.numpy as jnp
from weald.bench.common import make, recipe, taxa
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.run.boxes import REP, boxes

seed, YEARS, M, PARTS = int(sys.argv[1]), int(os.environ.get("YEARS", 13)), 5, 24
for k, v in json.loads(os.environ.get("RATES", "{}")).items():
    if not hasattr(rates, k):
        raise ValueError(f"no rates.{k}")
    setattr(rates, k, v)
N0, D, SD, H, SH = 1336.0, 15.4, 4.6, 14.7, 2.6
g = SyntheticGround.sites([{"t_mean": 4.0, "t_amp": 11.5, "precip": 650.0}] * M, patches=M, cell_m=100.0)


def forcing(years, read=g.forcing):
    f = dict(read(years))
    for k, v in list(f.items()):
        if np.ndim(v) >= 4 and np.shape(v)[3] == len(g.classes):
            f[k] = np.ascontiguousarray(np.asarray(v)[:, :, :, [1]])
    sh = np.shape(f["t_cold"])
    f["site_fraction"] = np.ones(sh + (1,))
    return f | {"gdd5": np.full(sh, 1195.0), "dams": np.full(sh, 8.0), "gyc_share": np.full(sh, 1.0), "seed_in": np.zeros(sh + (1,))}


g2 = type("G", (), {"pet_form": g.pet_form, "grid": g.grid, "classes": (g.classes[1],), "static": g.static,
                    "forcing": staticmethod(forcing), "accept": staticmethod(lambda *a: None)})()
cfg, name = boxes(young_end="low", seedling_end="hill", bog="none", drought_slopes=g.pet_form,
                  changes=dict(leaf_crown=(), drought_keep=(), disturbance="none"), edges="wrapped", light_even=True, seed_rain=0.0)
cfg |= json.loads(os.environ.get("ALSO", "{}"))
cfg["mortality"] = tuple(cfg["mortality"]) + tuple(x for x in os.environ.get("DEATHS", "").split(",") if x)
r = make(recipe(REP), g2, lib=taxa(["pine"]), **cfg)
m = r.model
st = r.init_state(0)
u = (np.arange(PARTS) + 0.5) / PARTS
z = np.array([NormalDist().inv_cdf(x) for x in u])
z = z / z.std()
for i, zi in enumerate(z):  # equal shares of the stems, by size; height goes with thickness (as a guess, wholly)
    st, _ = r.plant(st, "pine", np.full(st["frac"].shape, N0 * 0.09 / PARTS + (i % 2) * 1e-6), float(max(H + SH * zi, 5.0)), dbh=float(max(D + SD * zi, 4.0)), seed=seed, year=i)
p = m.live(r.params)


def read(st):
    h, n, q, _ = m._elements(st, p)
    h = np.asarray(h)
    n = np.broadcast_to(np.asarray(n), h.shape) * np.asarray(m.speaks(st["frac"]))[..., None] / (M * M)
    d = np.asarray(rates.stem_dbh(jnp.asarray(h), q))
    ba = n * np.pi * (d / 200) ** 2
    lay = np.asarray(m._tau(st, jnp.asarray(h), st["n"], q, m.stand_area(st["frac"]))).sum(-1)
    return {"stems": round(float(n.sum())), "ba": round(float(ba.sum()), 1), "h": round(float((n * h).sum() / n.sum()), 1), "dbh": round(float((n * d).sum() / n.sum()), 1),
            "m3": round(float((ba * h).sum() * rates.GB_FORM)), "cover": round(float((n * np.asarray(rates.crown_area(jnp.asarray(h), q))).sum() / 1e4), 2), "floor_light": round(float(np.exp(-lay).mean()), 3)}


def light_use(age):
    """LIGHT_AGE, "times,fall a year,age it is told at": light use set by the stand's age, no fall with height, kept to the source's scale."""
    if "LIGHT_AGE" in os.environ:
        times, k, at = map(float, os.environ["LIGHT_AGE"].split(","))
        one = jnp.ones_like(r.params["h_max"])
        r.params = {**r.params, "gb_scale": one * times * float(np.exp(-k * (age - at))), "gb_fall": one * 0.0}


a = read(st)
initial = st
dead = 0.0  # trunk area of the trees that died, at their last size: no entry, so a slot emptied is a death
for y in range(YEARS):
    light_use(52 + y)
    n0, d0 = np.asarray(st["n"]), np.asarray(rates.stem_dbh(st["h"], m._elements(st, p)[2]))
    st, _, _ = r.run(range(y, y + 1), state=st, seed=seed)
    gone = (n0 - np.asarray(st["n"])) * np.asarray(m.speaks(st["frac"]))[..., None]
    dead += float((gone * np.pi * (d0 / 200) ** 2).sum() / (M * M))
print(json.dumps({"seed": seed, "deaths": os.environ.get("DEATHS", ""), "also": os.environ.get("ALSO", ""), "rates": os.environ.get("RATES", ""), "start": a, "end": read(st), "dead_ba_yr": round(dead / YEARS, 3)}), flush=True)

# Optional paired diagnostic. With no entry, whole stems retain their slots.
if path := os.environ.get("FINN_SLOTS"):
    def slots(state):
        h, n, q, _ = m._elements(state, p)
        weights = np.asarray(n) * np.asarray(m.speaks(state["frac"]))[..., None] / (M * M)
        return weights, np.asarray(rates.stem_dbh(h, q))

    n, d = slots(initial)
    live, end = slots(st)
    np.savez(path, n=n, d=d, live=live, end=end)
