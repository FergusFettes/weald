"""The joint fit's eight numbers, from env FIT (json), patched into weald before a runner is made; returns Config overrides.
m_oak, m_beech, m_pine: White's ring width times m; share: Huber's pace share for kinds White leaves out; slow_dd: rates.SLOW_DD;
stress_p: Config.stress_p; crowd_k: rates.CROWD_K; ke1: multiplier on Huber's shade allometry slope kE1."""
import json, os
from weald.processes import rates

PACKAGE = dict(height_growth="split", open_pace=True, crowd_diameter=True, split_follow=True) | ({"split_room": True} if os.environ.get("ROOM") else {})  # ROOM=1: height pace by room


def apply():
    fit = json.loads(os.environ.get("FIT", "{}"))
    if not fit:
        return {}
    for k in ("oak", "beech", "pine"):
        age, ring = rates.WHITE_OPEN[k]
        rates.WHITE_OPEN[k] = (age, ring * fit.get(f"m_{k}", 1.0))
    rates.WHITE_OPEN_AS = fit.get("share", rates.WHITE_OPEN_AS)
    rates.SLOW_DD = fit.get("slow_dd", rates.SLOW_DD)
    rates.CROWD_K = fit.get("crowd_k", rates.CROWD_K)
    ke1, base = fit.get("ke1", 1.0), rates.slope_coefs
    rates.slope_coefs = lambda kla: (base(kla)[0], base(kla)[1] * ke1)
    return PACKAGE | ({"stress_p": fit["stress_p"]} if "stress_p" in fit else {})
