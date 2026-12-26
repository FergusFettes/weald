"""Do 10 or 12 mean diameter classes give back 40's stands under browsing? One site, 10 stands of 900 m2, every taxon seeded;
browsing through wights.browse.effect at a bitten share for all taxa; from bare ground and from a wood grown 200 years unbrowsed.
Told at 10, 30 and 100 years: stems per ha under 2 m, 2-5 m, over 5 m, passing 2 m in all, and crown by species.

uv run --with-editable WIGHTS_DIR python -I bench_box/class_check.py <n_bins> <bitten> <bare|grown> <seed>"""
import json
import sys

import numpy as np
from wights.browse import effect

from weald.bench.common import runner
from weald.core.model import RAW
from weald.ground.synthetic import SyntheticGround
from weald.taxa.library import load

nb, bitten, start, seed = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3], int(sys.argv[4])
lib = load("british15")
T = len(lib.names)


class Browsed:
    def __init__(self, g, fields):
        self.g, self.fields, self.grid, self.classes = g, fields, g.grid, g.classes

    def __getattr__(self, k):
        return getattr(self.g, k)

    def forcing(self, years):
        f = self.g.forcing(years)
        y = len(years)
        shape = (y,) + self.grid.shape + (1, T)
        return f | {k: np.broadcast_to(np.asarray(v, float), shape).copy() for k, v in self.fields.items()}


def make(fields):
    g = SyntheticGround.sites([{"t_mean": 9.0, "precip": 900}], patches=10)
    return runner("bins", Browsed(g, fields) if fields else g, lib=lib, n_bins=nb, bin_move="mean", dtype="float64", seed_rain=1.0)


def told(r, st):
    n, h = np.asarray(st["n"]), np.asarray(st["h"])  # (..., C, T, K)
    area = np.asarray(st["frac"])[..., None, None] * r.ground.grid.cell_m ** 2  # m2 per stand and class
    per_ha = lambda m: float((n * m).sum() / area.sum() * 1e4)  # noqa: E731
    return dict(under2=per_ha(h < 2), m2to5=per_ha((h >= 2) & (h < 5)), over5=per_ha(h >= 5))


out = []
st = None
if start == "grown":
    r0 = make({})
    st, _, _ = r0.run(range(0, 200), seed=seed)
b = np.full(T, bitten)
fields = effect(b) if bitten > 0 else {}
r = make(fields)
y0 = 200 if start == "grown" else 0
done = 0
for at in (10, 30, 100):
    st, obs, _ = r.run(range(y0 + done, y0 + at), seed=seed, state=st)
    done = at
    o = np.asarray(obs)[-1]
    ca = o[..., RAW.index("ca")].reshape(-1, T).sum(0)
    row = dict(n_bins=nb, bitten=bitten, start=start, seed=seed, year=at) | told(r, st) | {"crown": {t: round(float(v), 1) for t, v in zip(lib.names, ca)}}
    out.append(row)
    print(json.dumps(row), flush=True)
