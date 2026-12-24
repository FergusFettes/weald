"""Time weald on a 50x50 1 km catena by knob: per-year seconds after compile, peak memory."""
import json, sys, time
import resource
import jax, numpy as np
from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround

arm = json.loads(sys.argv[1]); n = int(arm.pop("n", 50)); yrs = int(arm.pop("years", 50))
g = SyntheticGround.landform("catena", n=n, cell_m=1000.0)
r = runner("bins", g, **arm)
t0 = time.time(); st, raw, _ = r.run(range(0, 10)); jax.block_until_ready(raw); tc = time.time() - t0
t0 = time.time(); st, raw, _ = r.run(range(10, 10 + yrs), state=st); jax.block_until_ready(raw); dt = (time.time() - t0) / yrs
land = int(np.asarray(g.grid.land).sum()) if g.grid.land is not None else n * n
print(json.dumps(dict(arm=sys.argv[1], cells=land, compile_s=round(tc, 1), s_per_yr=round(dt, 4),
                      us_per_cell_yr=round(dt / land * 1e6, 2), rss_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == 'darwin' else 1e6), 2),
                      gpu_peak_gb=round((jax.devices()[0].memory_stats() or {}).get('peak_bytes_in_use', 0) / 1e9, 2),
                      device=str(jax.devices()[0]))))
