"""Building. What holds big stems' growth down in a closed stand under the preset: for each stem over 30 cm in one year, its growth in
full light, the cut by shade at its top (light_response_94) and the cut by the stand's caught light (light_budget).
Bench: bench_box/rannoch_ba.py. args: kind seed year   env GUSTS=<npz>"""
import json
import os
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import jax
import numpy as np

from weald.processes import rates

KIND, SEED, YEAR = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
seen = []
budget = rates.light_budget


def watched(h, n, g, L, p, frac_ndim, floor, area, rsds, dd=None, leaf=None):
    s = budget(h, n, g, L, p, frac_ndim, floor, area, rsds, dd=dd, leaf=leaf)
    f = rates.light_response_94(L, p["kla94"])
    one = rates.light_response_94(L * 0 + 1.0, p["kla94"])
    one, f = (rates.combine([x, L * 0 + 1.0], b["r"].model.cfg.combine) if "r" in b else x for x in (one, f))  # as it enters growth
    jax.debug.callback(lambda *a: seen.append([np.asarray(x) for x in a]), rates.stem_dbh(h, p), h, n, L, f / one, s, dd)
    return s


rates.light_budget = watched
os.environ |= {"READ": str(YEAR)} | ({"PLACE": "lowland", "START": "thick"} if KIND in ("oak", "beech") else {})
sys.argv = ["rannoch_ba.py", KIND, "low", str(SEED)]
b = {}
with redirect_stdout(StringIO()):
    b |= {"__name__": "bench"}
    exec(compile(Path("bench_box/rannoch_ba.py").read_text(), "rannoch_ba.py", "exec"), b)
    seen.clear()
    b["r"].run(range(YEAR, YEAR + 1), state=b["st"], seed=SEED)
    jax.effects_barrier()
d, h, n, L, shade, s, dd = (np.broadcast_to(x, seen[-1][2].shape).ravel() for x in seen[-1])
ba = n * np.pi / 4e4 * d**2
all7 = d >= 7
dq = np.sqrt((n * d**2)[all7].sum() / n[all7].sum())
above = np.array([ba[h > x + 2].sum() for x in h]) / ba.sum()  # over the whole bench: share of trunk in trees 2 m taller or more
on = (n > 0) & (d >= 30)
rel, over = d[on] / dq, above[on]
d, h, L, shade, s, dd = d[on], h[on], L[on], shade[on], s[on], dd[on]
got, full = dd * s, dd / np.maximum(shade, 1e-9)
slow = got < 0.1
mid = lambda x, w: [round(float(q), 3) for q in np.percentile(x[w], (10, 50, 90))] if w.any() else None  # noqa: E731
print(json.dumps({"kind": KIND, "seed": SEED, "year": YEAR, "stems": int(on.sum()), "slow_share": round(float(slow.mean()), 2),
                  "slow_if_no_shade": round(float((full * s < 0.1).mean()), 2), "slow_if_no_budget": round(float((dd < 0.1).mean()), 2),
                  "slow_if_neither": round(float((full < 0.1).mean()), 2),
                  "mean_cm": round(float(dq), 1), "over_mean": int((rel >= 1).sum()), "slow_share_over_mean": round(float(slow[rel >= 1].mean()), 2),
                  "by_mean": {k: [int(w.sum()), round(float(slow[w].mean()), 2) if w.any() else None]
                              for k, w in (("under 1", rel < 1), ("1 to 1.5", (rel >= 1) & (rel < 1.5)), ("over 1.5", rel >= 1.5))},
                  "slow_share_under_mean": round(float(slow[rel < 1].mean()), 2),
                  **{f"{k}_{w}": mid(x, m) for k, x in {"dbh": d, "height": h, "light": L, "shade_cut": shade, "budget_cut": s, "full_light_cm": full, "got_cm": got, "dbh_over_mean": rel, "trunk_2m_above": over}.items()
                     for w, m in (("slow", slow), ("rest", ~slow))}}))
