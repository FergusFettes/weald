"""Building. The wood account of one closed pine stand on bench_box/rannoch_ba.py, ten years about 50, 70 and 90, beside Booklet 34 class 6.
args: seed   env GUSTS=<npz> RATES=<json, as the bench>. Prints one JSON line."""
import csv
import json
import os
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from weald.processes import rates
from weald.processes.registry import get

SEED = int(sys.argv[1])
WINDOWS = ((45, 55), (65, 75), (85, 95))
os.environ["READ"] = "45"
sys.argv = ["rannoch_ba.py", "pine", "low", str(SEED)]
with redirect_stdout(StringIO()):
    b = {"__name__": "bench"}
    exec(compile(Path("bench_box/rannoch_ba.py").read_text(), "rannoch_ba.py", "exec"), b)  # its state is wanted, not its print
r, m, p, st = (b[k] for k in ("r", "m", "p", "st"))
HA = b["M"] ** 2


def look(st):
    h, n, q, _ = m._elements(st, p)
    area = m.stand_area(st["frac"])
    speak = np.asarray(m.speaks(st["frac"]))[..., None]
    tau = m._tau(st, h, n, q, area)
    mid, floor = rates_light(tau)
    leaf = n * rates.leaf_area(h, q, q["fol94_a1"], q["fol94_a2"]) * m._light_at(mid, h)
    caught = rates.GB_PAR * rates.RSDS * 365 * (1 - floor) * area  # MJ a stand a year
    fall = jnp.clip(1 - rates.GB_FALL * h / q["h_max"], 0, 1)
    cap = caught[..., None] * leaf / jnp.maximum(leaf.sum(-1, keepdims=True), 1e-12) * q["gb_eps"] * rates.GB_SCALE * fall
    return [np.asarray(x) for x in (h, rates.stem_dbh(h, q), n * speak, cap * speak, floor, fall * leaf, leaf)]


rates_light = get("light", "layered_beer_lambert").fn
out, yr = {}, 45
for a, z in WINDOWS:
    if a > yr:
        st, _, _ = r.run(range(yr, a), state=st, seed=SEED)
    yr = z
    tot = dict.fromkeys(("m3", "ba", "cap", "held", "caught", "use"), 0.0)
    d_gain = h_gain = 0.0
    for y in range(a, z):
        h0, d0, n0, cap, floor, fl, lf = look(st)
        st, _, _ = r.run(range(y, y + 1), state=st, seed=SEED)
        h1, d1, n1 = look(st)[:3]
        live = np.where(d1 >= d0 - 1e-6, np.minimum(n0, n1), 0.0)  # survivors' growth; the dead lay on nothing in their last year
        wood = live * rates.GB_FORM * np.pi / 40000 * (d1**2 * h1 - d0**2 * h0)
        tot["m3"] += wood.sum() / HA
        tot["ba"] += (live * np.pi / 40000 * (d1**2 - d0**2)).sum() / HA
        tot["cap"] += cap.sum() / HA
        tot["held"] += wood[wood > 0.97 * cap].sum() / HA
        tot["caught"] += (1 - floor).mean()
        tot["use"] += fl.sum() / lf.sum()
        w = live * d0**2
        d_gain += (w * (d1 - d0)).sum() / w.sum()
        h_gain += (w * (h1 - h0)).sum() / w.sum()
    k = z - a
    light = rates.GB_PAR * rates.RSDS * 365 * tot["caught"] / k
    top = np.sort(np.repeat(h1[n1 > 0], 1))[-100 * HA:].mean()
    out[(a + z) // 2] = {
        "caught_share": round(tot["caught"] / k, 3), "caught_mj_m2": round(light), "m3_ha_yr": round(tot["m3"] / k, 2), "ba_ha_yr": round(tot["ba"] / k, 2),
        "budget_m3": round(tot["cap"] / k, 2), "share_of_wood_held_by_light": round(tot["held"] / tot["m3"], 2), "g_a_mj": round(tot["m3"] / k / 1e4 * 420e3 / light, 3),
        "use_after_fall": round(rates.GB_SCALE * 0.35 * tot["use"] / k, 3), "m_a_cm": round(h_gain / d_gain, 2), "top_h": round(float(top), 1),
        "ba_ha": round(float((n1 * np.pi * (d1 / 200) ** 2).sum() / HA), 1)}
print(json.dumps({"seed": SEED, "rates": os.environ.get("RATES", ""), "model": out}))

if SEED == 1:
    t = {int(x["age"]): x for x in csv.DictReader(open("checks/data/bk34_main_crop.csv")) if (x["species"], x["yield_class"]) == ("SP", "6")}
    vol = {a: rates.GB_FORM * float(x["ba_m2_ha"]) * float(x["top_height_m"]) for a, x in t.items()}
    print("book class 6, standing m3 by the same form and top height:", {a: round(vol[a]) for a in (45, 55, 65, 75, 85, 95)},
          "m a cm of mean stem:", {c: round((float(t[c + 5]["top_height_m"]) - float(t[c - 5]["top_height_m"])) / (float(t[c + 5]["mean_dbh_cm"]) - float(t[c - 5]["mean_dbh_cm"])), 2) for c in (50, 70, 90)})
