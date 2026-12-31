"""Building only. Replay Carron geometry through Model._gales, then rescore the saved pure stands."""
import csv
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.taxa.library import load


def carron():
    data = Path(__file__).resolve().parents[1] / "checks/data"
    stands = np.genfromtxt(data / "carron1968_stands.csv", delimiter=",", names=True)
    classes = np.genfromtxt(data / "carron1968.csv", delimiter=",", names=True)
    nb = np.mean((classes["height_lo_m"] + classes["height_hi_m"]) / 2)
    ground = SyntheticGround.sites([{"t_mean": 8., "precip": 1400.}], patches=1, cell_m=10.)
    lib = load("british15+british_more").subset(["spruce"])
    r = runner("individuals", ground, lib=lib, disturbance="storm", storm_rule="gales_pulse", patch_m2=None)
    m = r.model
    h, n, d = (jnp.asarray(stands[k])[:, None] for k in ("height_mid_m", "trees_ha", "mean_dbh_cm"))
    # One representative slot per 100 m². Match check 4.5b's diameter,
    # crown breadth (spacing), soil and neighbouring height exactly.
    n = n / 100
    state = dict(tx=jnp.zeros_like(h, dtype=int), h=h, n=n, frac=jnp.ones(len(h)))
    _, _, pe, _ = m._elements(state, m.live(r.params))
    pe["d0"] = d - rates.dbh(h, pe["h_max"])
    pe["ca_coef"] = jnp.pi * (100 / n) / (4 * d**1.5)
    forcing = dict(h_nb=nb, creg_soil=rates.CREG_REF / rates.CREG_A["spruce"])
    for drag in ("pine", "spruce"):
        p = dict(pe)
        if drag == "pine":
            p["drag_c"], p["drag_n"] = rates.DRAG_CN["pine"]
        fall = m._gales(state, h, n, p, 38 * rates.GUST_MEAN, forcing, lambda x: jnp.asarray(x)[..., None])
        print(drag, np.round(100 * np.asarray(fall).ravel(), 1))


def rescore():
    with Path(__file__).with_name("storm_pulse.csv").open() as f:
        rows = list(csv.DictReader(f))
    for kind in ("pine", "oak"):
        for spread in (0, .15, .18, .25):
            group = [r for r in rows if r["kind"] == kind and r["rule"] == "gales_pulse" and float(r["spread"]) == spread]
            area = np.array([float(r["area200"]) for r in group])
            passed = area < 56.5 if kind == "pine" else (30 <= area) & (area <= 41)
            assert len(area) == 9
            print(kind, spread, round(area.mean(), 1), passed.sum())


if __name__ == "__main__":
    carron()
    rescore()
