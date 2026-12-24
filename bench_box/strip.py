"""A window of landsim's grid from 11,700 BP to today, coarse weald: per-cell basal area by taxon (m2/ha) and crown cover
each century, float16, to bench_box/<label>/."""
import json, os, sys, time
from pathlib import Path
import jax, numpy as np
from weald.bench.common import runner
from weald.core.model import RAW
from weald.ground.landsim import LandsimGround
arm = json.loads(sys.argv[1]); label = arm.pop("label")
S = Path(os.environ.get("LANDSIM", "/work/landsim"))
y0, x0, ny, nx = arm.pop("y0"), arm.pop("x0"), arm.pop("ny"), arm.pop("nx"); years = arm.pop("years", 11700); ch = arm.pop("chunk", 100)
g = LandsimGround(S / "stores/britain-1km.zarr", S / "forcing/britain-1km/delta-hadcm3", S / "water/water/run50.zarr", y0=y0, x0=x0, ny=ny, nx=nx)
r = runner("bins", g, gdd_scale="gdd5", **arm); r.chunk, r.hold, r.frames = ch, True, True
out = Path("bench_box") / label; out.mkdir(parents=True, exist_ok=True)
ba_i, ca_i = RAW.index("ba"), RAW.index("ca")
cell_ha = 100.0
frames_ba, frames_ca, bps = [], [], []
st = None; t0 = time.time()
for start in range(0, years, ch):
    st, raw, area = r.run(range(start, min(start + ch, years)), state=st)
    a = np.asarray(raw)[-1]  # (ny, nx, C, T, RAW), per stand
    frames_ba.append((a[..., ba_i].sum(-2) / cell_ha).astype(np.float16))  # m2 per ha of cell
    frames_ca.append(np.clip(a[..., ca_i].sum((-1, -2)) / 1e6, 0, 1).astype(np.float16))
    bps.append(11700 - (min(start + ch, years) - 1))
np.savez_compressed(out / "frames.npz", ba=np.stack(frames_ba), cover=np.stack(frames_ca), years_bp=np.asarray(bps), taxa=np.asarray(r.model.taxa),
                    land=g.grid.land, y0=y0, x0=x0)
dt = time.time() - t0; land = int(g.grid.land.sum())
print(json.dumps(dict(label=label, land=land, s=round(dt), us_cell_yr=round(dt / years / land * 1e6, 3),
                      gpu_peak_gb=round((jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0) / 1e9, 2))))
