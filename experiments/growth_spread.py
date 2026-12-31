"""Building. How fast the stems of closed stands thicken in weald, by size, over ten years: the share in each growth step of the
build reserves' death table (adult-death-by-growth.csv, trees alive at the second visit), and the deaths a year the table would
give those stems against the deaths they had. Benches: bench_box/rannoch_ba.py. args: kind seed   env GUSTS=<npz> RATES DEATHS ALSO"""
import json
import os
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np

KIND, SEED = sys.argv[1], int(sys.argv[2])
STEPS, SIZES, YEARS = (0.03, 0.1, 0.2, 0.3, 0.5), ((7, 15), (15, 30), (30, 999)), (100, 150, 200)
os.environ |= {"READ": "90"} | ({"PLACE": "lowland", "START": "thick"} if KIND in ("oak", "beech") else {})
sys.argv = ["rannoch_ba.py", KIND, "low", str(SEED)]
with redirect_stdout(StringIO()):
    b = {"__name__": "bench"}
    exec(compile(Path("bench_box/rannoch_ba.py").read_text(), "rannoch_ba.py", "exec"), b)  # its state is wanted, not its print
r, st, trees = b["r"], b["st"], b["trees"]
out, yr = {}, 90
for t in YEARS:
    if t - 10 > yr:
        st, _, _ = r.run(range(yr, t - 10), state=st, seed=SEED)
    d0, n0 = trees(st)
    st, _, _ = r.run(range(t - 10, t), state=st, seed=SEED)
    d1, n1 = trees(st)
    yr = t
    live = (n1 > 0) & (n0 > 0) & (d1 >= d0 - 1e-6)
    step = np.digitize((d1 - d0) / 10, STEPS)
    out[t] = {}
    for lo, hi in SIZES:
        on = live & (d0 >= lo) & (d0 < hi)
        n = n1[on].sum()
        if n:
            out[t][f"{lo}-{hi}"] = {"stems_ha": round(float(n / b["M"] ** 2)), "share": [round(float(n1[on & (step == i)].sum() / n), 2) for i in range(6)],
                                    "mean_cm_yr": round(float((n1 * (d1 - d0) / 10)[on].sum() / n), 3)}
print(json.dumps({"kind": KIND, "seed": SEED, "deaths": os.environ.get("DEATHS", ""), "rates": os.environ.get("RATES", ""), "at": out}))
