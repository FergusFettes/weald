"""Building only. Can measured conifer frequency scaling replace the fitted period?"""
from pathlib import Path

import numpy as np

from checks.c4_5b_felling import _park_scores, _stand_scores

DATA = Path(__file__).resolve().parents[1] / "checks/data"


def frequency(taxon, h, dbh, pooled):
    """Hz, Moore eqs. 2.7 and 2.10. Height in metres and DBH in cm."""
    x = dbh / h**2
    if pooled:
        return 0.0766 + 3.1219 * x
    return 0.0948 + (3.4317 - (0.7765 if taxon == "pine" else 0)) * x


def score(length, pooled, *, pine_hold=1.0):
    # Scaling duration by length is equivalent to dividing period by length.
    def effective_period(taxon, h, dbh):
        return 1 / (length * frequency(taxon, h, dbh, pooled))

    return _stand_scores(DATA.joinpath, period=effective_period, capped=True, digits=10, pine_hold=pine_hold)


def run(pooled):
    full = score(1., pooled)
    print("pooled", pooled)
    print("pine", [full["stands_shelter_" + wind] for wind in ("lo", "mid", "hi")])
    print(full["stands_shelter_pct"], full["carron_shelter_pct"])
    # Every class is nondecreasing in duration up to the first peak,
    # then constant. The first failing length bounds all feasible ones.
    def fails(s):
        return max(s["carron_shelter_pct"][-3:]) > 70

    assert fails(full)
    lo, hi = 0., 1.
    for _ in range(20):
        mid = (lo + hi) / 2
        if fails(score(mid, pooled)):
            hi = mid
        else:
            lo = mid
    upper = score(hi, pooled)
    assert fails(upper) and lo > 0 and not fails(score(lo, pooled))
    seen = np.genfromtxt(DATA / "storm1987_pine_stands.csv", delimiter=",", names=True)["area_blown_pct"]
    # Ignore all overprediction. Even perfect removal of it cannot
    # overcome the shortfall at the longest admissible pulse.
    print("length bracket", lo, hi, upper["carron_shelter_pct"])
    print("pine upper", upper["stands_shelter_pct"])
    print("error lower bound", np.maximum(seen - upper["stands_shelter_pct"], 0).mean())


if __name__ == "__main__":
    print(_park_scores())
    for pooled in (False, True):
        run(pooled)
