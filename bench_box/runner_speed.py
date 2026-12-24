"""Speed and GPU memory of whole runs by setting: hold (ground once a chunk), frames (last year only), chunk."""
import json, sys, time
import jax
from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround
arm = json.loads(sys.argv[1]); n = int(arm.pop("n", 200)); ch = int(arm.pop("chunk", 10))
hold, frames = bool(arm.pop("hold", False)), bool(arm.pop("frames", False))
g = SyntheticGround.landform("catena", n=n, cell_m=1000.0)
r = runner("bins", g, **arm); r.chunk, r.hold, r.frames = ch, hold, frames; cells = n * n
st, raw, _ = r.run(range(0, ch)); jax.block_until_ready(raw)
Y = 5 * ch; t0 = time.time(); st, raw, _ = r.run(range(ch, ch + Y), state=st); dt = (time.time() - t0) / Y
peak = (jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0) / 1e9
print(json.dumps(dict(arm=sys.argv[1], cells=cells, ms_yr=round(dt * 1e3, 2), us_cell_yr=round(dt / cells * 1e6, 3), gpu_peak_gb=round(peak, 2))))
