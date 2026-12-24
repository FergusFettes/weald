"""Bridge test: one 50 km landsim tile from 11,700 BP at full detail and with national coarsenings, one at a time.
Every thousand years: domain crown-area shares and basal area by taxon, and stems by diameter class."""
import json, os, sys, time
from pathlib import Path
import jax, numpy as np
from weald.bench.common import runner
from weald.core.model import RAW
from weald.ground.landsim import LandsimGround
from weald.ground.parts import PartedGround
arm = json.loads(sys.argv[1]); label = arm.pop("label")
if arm.pop("x64", True):
    jax.config.update("jax_enable_x64", True)
S = Path(os.environ.get("LANDSIM", "/work/landsim"))
parts, hold, frames = arm.pop("parts", 1), arm.pop("hold", False), arm.pop("frames", True)
g = LandsimGround(S / "stores/britain-1km.zarr", S / "forcing/britain-1km/delta-hadcm3", S / "water/water/run50.zarr", y0=705, x0=555, ny=50, nx=50)
g = PartedGround(g, parts) if parts > 1 else g
r = runner("bins", g, gdd_scale="gdd5", seed_rain=1.0, **arm); r.chunk, r.hold, r.frames = 100, hold, frames
m = r.model; edges = np.array([0, 10, 20, 40, 80, 1e9])
d_bins = np.asarray(m.d_bins); cls = np.digitize(d_bins, edges) - 1
out = {"years_bp": [], "ca": [], "ba": [], "stems_by_d": []}
st = None; t0 = time.time()
for start in range(0, int(os.environ.get("YEARS", 11700)), 100):
    st, raw, area = r.run(range(start, start + 100), state=st)
    if (start + 100) % 1000 == 0 or start + 100 == 11700:
        a = np.asarray(raw)[-1]
        out["years_bp"].append(11700 - (start + 99))
        out["ca"].append(a[..., RAW.index("ca")].sum((0, 1, 2)))
        out["ba"].append(a[..., RAW.index("ba")].sum((0, 1, 2)))
        n = np.asarray(st["n"]).sum((0, 1, 2))  # (T, K)
        out["stems_by_d"].append(np.stack([n[:, cls == i].sum(-1) for i in range(len(edges) - 1)], -1))
dt = time.time() - t0
Path("bench_box/bridge").mkdir(parents=True, exist_ok=True)
np.savez(f"bench_box/bridge/{label}.npz", **{k: np.asarray(v) for k, v in out.items()}, taxa=np.asarray(m.taxa), seconds=dt)
print(json.dumps(dict(label=label, s=round(dt), us_cell_yr=round(dt / 11700 / int(g.grid.land.sum()) * 1e6, 3))))
