"""Spread of storm loss in one 250 m Lakes-like cell: K=1, K=4, K=4 + storm_spread; yearly gusts, 1000 yr, 3 seeds."""
import sys, json, numpy as np
from weald.bench.common import runner

from weald.ground.synthetic import SyntheticGround
from weald.core.model import RAW
from weald.processes import rates

# Gumbel through the bulletin's 10-yr 30 m/s and 300-yr 43 m/s (wold-storms.md); 'windy' adds 5 m/s (prior, uplands)
def gumbel(T): return -np.log(-np.log(1 - 1 / T))
SCALE = 13.0 / (gumbel(300) - gumbel(10)); LOC = 30.0 - gumbel(10) * SCALE

class Gusty:
    def __init__(self, inner, shift, seed):
        self.inner, self.shift, self.rng = inner, shift, np.random.default_rng(1000 + seed)
        self.classes, self.yearly, self.grid = inner.classes, getattr(inner, "yearly", False), inner.grid
        self.cache = {}
    def static(self): return self.inner.static()
    def accept(self, y, f): self.inner.accept(y, f)
    def forcing(self, years):
        f = dict(self.inner.forcing(years))
        g = np.array([self.cache.setdefault(y, LOC + self.shift + SCALE * self.rng.gumbel()) for y in years])
        f["gust"] = g[:, None, None] * np.ones((1,) + self.grid.shape)
        return f

K, cfg, shift, seed, out = int(sys.argv[1]), json.loads(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
base = SyntheticGround.sites([{"t_mean": 8.5, "t_amp": 5.5, "precip": 1800.0}], patches=1, cell_m=250.0)
g = Gusty(base, shift, seed)

run = runner("bins", g, seed_rain=1.0, disturbance="storm", disturbance_interval=None, **cfg)
st, raw, area = run.run(range(0, 1000), seed=seed)
taxa = list(run.lib.names) if hasattr(run.lib, "names") else None
ba = raw[..., RAW.index("ba")]; fel = raw[..., RAW.index("felled")]; stems = raw[..., RAW.index("stems")]
# girth: final bins, dbh per bin from heights
h, n, pe, gather = run.model._elements(st, run.params)
d = np.asarray(rates.stem_dbh(h, pe)); n = np.asarray(n)
np.savez(out, ba=ba, felled=fel, stems=stems, area=area, d=d, n=n, taxa=np.array(taxa if taxa else []),
         gust=np.array([g.cache[y] for y in range(1000)]) if K == 1 else np.array([g.inner.cache[y] for y in range(1000)]))
print("ok", out, ba.shape, d.shape)
