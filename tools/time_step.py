"""Seconds per simulated year of the default bins model on a 64 x 64 island: `uv run tools/time_step.py [n] [years]`."""

import sys
import time

import numpy as np

from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround

n = int(sys.argv[1]) if len(sys.argv) > 1 else 64
years = int(sys.argv[2]) if len(sys.argv) > 2 else 40
g = SyntheticGround.landform("island", n=n)
frac = g.site_fraction
active = (frac > 0) & ~np.array([c.treeless for c in g.classes])
print(f"{n}x{n}, {frac.shape[-1]} classes: {active.mean():.0%} of cell-class stands can hold trees")
run = runner("bins", g, seed_rain=1.0)
st = run.init_state()
run.run(range(10), state=st)  # compile
t = time.perf_counter()
st2, raw, _ = run.run(range(10, 10 + years), state=st)
raw.block_until_ready() if hasattr(raw, "block_until_ready") else None
dt = (time.perf_counter() - t) / years
print(f"{dt * 1000:.1f} ms per year; stems {float(np.asarray(st2['n']).sum()):.6g}; checksum {float(np.asarray(raw).sum()):.17g}")
