import json, sys, time
from pathlib import Path
import numpy as np
from weald.bench.common import runner
from weald.ground.landsim import LandsimGround
from weald.taxa.library import load
kw = json.loads(sys.argv[1]); S = Path("/work/landsim")
lib = load("british15").subset(["birch", "pine", "hazel", "oak", "elm", "alder", "lime", "ash", "beech", "willow", "juniper", "aspen", "yew", "holly"])
t0 = time.time()
g = LandsimGround(S / "stores/britain-1km.zarr", S / "forcing/britain-1km/delta-hadcm3", S / "water/water/run50.zarr", y0=780, x0=440, ny=260, nx=220,
                  edges=Path("bench_box/edges/edges.json"), taxa=tuple(lib.names))
r = runner("bins", g, lib=lib, gdd_scale="gdd5", seed_rain=0.0, n_bins=10, dtype="float32", **kw); r.chunk, r.hold, r.frames = 100, True, True
t1 = time.time(); st, raw, _ = r.run(range(0, 100)); t2 = time.time(); st, raw, _ = r.run(range(100, 200), state=st); t3 = time.time()
print(json.dumps(dict(kw=kw, build=round(t1 - t0), first_century=round(t2 - t1), second=round(t3 - t2))))
