"""A 50 km landsim tile: class mix, then a timed coarse run from 11,700 BP with frames each century."""
import json, os, sys, time
from pathlib import Path
import jax, numpy as np
from weald.bench.common import runner
from weald.ground.landsim import LandsimGround
S = Path(os.environ.get("LANDSIM", Path.home() / "worldtree/personal/sim"))
arm = json.loads(sys.argv[1]); y0, x0, n = arm.pop("y0", 705), arm.pop("x0", 555), arm.pop("n", 50)
years = arm.pop("years", 1000); ch = arm.pop("chunk", 100)
g = LandsimGround(S / arm.pop("store", "data/stores/britain-1km.zarr"), S / arm.pop("caches", "data/forcing/britain-1km/delta-hadcm3"),
                  Path(arm.pop("run50", str(Path.home() / "tmp/landsim/water/run50.zarr"))), y0=y0, x0=x0, ny=n, nx=n)
f0 = g.forcing(range(0, 1)); fr = f0["site_fraction"][0][g.grid.land]
print("land", int(g.grid.land.sum()), "class shares", np.round(fr.mean(0), 3), "classes>1% per cell", round(float((fr > 0.01).sum(-1).mean()), 2))
r = runner("bins", g, gdd_scale="gdd5", **arm); r.chunk, r.hold, r.frames = ch, True, True
t0 = time.time(); st, raw, area = r.run(range(0, ch)); jax.block_until_ready(raw); tc = time.time() - t0
t0 = time.time(); st, raw, area = r.run(range(ch, years), state=st); dt = (time.time() - t0) / (years - ch)
land = int(g.grid.land.sum()); peak = (jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0) / 1e9
ba = np.asarray(raw)[-1]
print(json.dumps(dict(arm=sys.argv[1], land=land, first_chunk_s=round(tc, 1), ms_yr=round(dt * 1e3, 2), us_cell_yr=round(dt / land * 1e6, 3), gpu_peak_gb=round(peak, 2), raw_shape=list(ba.shape), device=str(jax.devices()[0]))))
np.save(Path(os.environ.get("OUT", ".")) / "raw_last.npy", ba)
