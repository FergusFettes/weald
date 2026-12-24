"""Every block's wooded stands by century from the ground alone (no trees): which blocks empty, and which refill."""
import json, os
from pathlib import Path
import numpy as np
from weald.ground.landsim import LandsimGround
from weald.run.national import blocks
import zarr
S = Path(os.environ.get("LANDSIM", "/work/landsim")); by, bx = 260, 220
w = zarr.open_group(str(S / "water/water/run50.zarr"), mode="r")
land = (np.asarray(w["wetland_type"][:]) != 255).any(0)
out = {}
for b in blocks(*land.shape, by, bx, land):
    g = LandsimGround(S / "stores/britain-1km.zarr", S / "forcing/britain-1km/delta-hadcm3", S / "water/water/run50.zarr", y0=b.y0, x0=b.x0, ny=b.ny, nx=b.nx)
    n = []
    for y in range(0, 11700, 100):
        fr = g._century(g._bp(y))["site_fraction"]
        n.append(int((fr[..., :4] > 0).any(-1).sum()))
    n = np.array(n)
    empty = np.nonzero(n == 0)[0]
    refill = bool(len(empty) and (n[empty[0]:] > 0).any())
    out[f"{b.y0},{b.x0}"] = dict(first=int(n[0]), min=int(n.min()), first_empty_bp=int(11700 - 100 * empty[0]) if len(empty) else None, refills=refill)
    print(json.dumps({f"{b.y0},{b.x0}": out[f"{b.y0},{b.x0}"]}), flush=True)
