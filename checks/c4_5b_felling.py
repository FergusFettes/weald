"""4.5b Felling in one storm. Test: Scots pine area blown in the 16 October 1987 storm by planting class (FC Bulletin 87,
Table 3: South Downs, Weald and Suffolk districts), against each class's top height in 1986 (FC Booklet 34 Graph 1, yield
class 8-10, read by eye +-1.5 m). Gust 41-51 m/s (Bulletin 87 p. 5); scored at 45 with the band in parts. Carron Valley
1968 (Bulletin 45 Table 10) shaped the lift rule's height step and is not scored. Corsican pine has no height here."""

import csv

import numpy as np

from weald.processes import rates

CHECK = dict(
    id="4.5b", mark="better than gust alone", data=["checks/data/storm1987_pine.csv", "checks/data/carron1968.csv"],
    licence="figures quoted from Forestry Commission Bulletins 45 and 87 and Booklet 34 (Crown copyright)",
    kind="open",
    expected="lift (Carron step, stands as exposed): too steep, about 0 % at 6 m and 95-100 % from 15 m; mean error 30-45 points, "
             "worse than the best single share (about 25); quine prior 30-40 points; both FAIL. "
             "Stage 2a (anchorage by species and soil, Nicoll 2006; pine on free-draining soil against Carron's spruce on gley "
             "and peaty soil): 11-16 points, no better than stage 1 within this test's resolution",
    levels=["quick", "standard", "full"], minutes=1,
)
GUST, BAND = 45.0, (41.0, 51.0)


def run(level, data):
    rows = [r for r in csv.DictReader(open(data.file("storm1987_pine.csv"))) if r["species"] == "scots_pine"]
    h = np.array([float(r["top_height_m"]) for r in rows])
    seen = np.array([float(r["area_blown_pct"]) for r in rows])
    err = lambda p: float(np.mean(np.abs(100 * np.asarray(p) - seen)))  # noqa: E731
    lift = {g: err(rates.storm_fall_lift(h, g)) for g in (BAND[0], GUST, BAND[1])}
    quine = err(rates.storm_fall(h, GUST))
    anchored = err(rates.storm_fall_lift(h, GUST, creg=rates.creg("pine", "A")))
    base = float(np.mean(np.abs(seen.mean() - seen)))
    v = lift[GUST]
    return dict(value=v, unit="mean error, points of area", baseline=base, passed=v < base, n=len(seen),
                parts={"lift_41": lift[BAND[0]], "lift_51": lift[BAND[1]], "quine": quine, "anchored": anchored,
                       "lift_pct": [round(100 * float(x), 1) for x in rates.storm_fall_lift(h, GUST)]},
                note="baseline: the best single share for every class, fitted to the test itself, so generous")
