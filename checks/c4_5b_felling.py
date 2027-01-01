"""4.5b Felling in one storm. Test: Scots pine area blown in the 16 October 1987 storm by planting class (FC Bulletin 87,
Table 3: South Downs, Weald and Suffolk districts), against each class's top height in 1986 (FC Booklet 34 Graph 1, yield
class 8-10, read by eye +-1.5 m). Gust 41-51 m/s (Bulletin 87 p. 5); scored at 45 with the band in parts. Carron Valley
1968 (Bulletin 45 Table 10) shaped the lift rule's height step and is not scored. Corsican pine has no height here."""

import csv

import numpy as np

from weald.processes import rates
from weald.taxa.library import load

CHECK = dict(
    id="4.5b", mark="better than gust alone; for the load side with shelter (stage 4): 1987 stands no worse than lift's 13.9, parkland oak and beech each under 30 %, and a height step at Carron (under 6.5 m below 15 %, above 7.5 m over 30 %); then Lothar once", data=["checks/data/storm1987_*.csv", "checks/data/carron1968.csv"],
    licence="figures quoted from Forestry Commission Bulletins 45 and 87 and Booklet 34 (Crown copyright)",
    kind="open",
    expected="lift (Carron step, stands as exposed): too steep, about 0 % at 6 m and 95-100 % from 15 m; mean error 30-45 points, "
             "worse than the best single share (about 25); quine prior 30-40 points; both FAIL. "
             "Stage 2a (anchorage by species and soil, Nicoll 2006; pine on free-draining soil against Carron's spruce on gley "
             "and peaty soil): 11-16 points, no better than stage 1 within this test's resolution. "
             "Parkland (Bulletin 87 Tables 6-7, uprooting only: oak 6.1 %, beech 14.5 %, pine at most 15 % (all damage)): "
             "open-grown, so height above neighbours is full height, which is hard on the rule. With weald's sizes (0.9 h_max) "
             "and 2a anchorage: oak 85-98 %, beech 95-100 %, pine 85-98 %; at 22 m all three 55-80 %. Far too high: FAIL. "
             "Stage 3, gales load side (after scratch ratios, before this code): 1987 stands from Booklet 34 tables, mean wind 45/1.7: "
             "12-22 points; Carron (build) 85-99 % at every height, missing its step; parkland (build, sizes assumed) oak 20-40 %, "
             "beech 70-85 %, pine 40-60 %, too high. 1987 stands looked at 3 times before stage 4 (lift, anchored, gales); "
             "stage 4 is chosen on Carron and parkland alone. Stage 4 expected (shelter: neighbours are the forest's mean crop "
             "height, every class equal, applied alike to Carron and 1987; parkland gust 36 m/s, Bulletin 97 p. 90): Carron step "
             "present (0 % to 6.75 m, about 90 % above 8 m); parkland oak 1-5 %, beech 10-25 %; 1987 stands 17-22 points, "
             "the young classes sheltered to 0 %: misses the 13.9 mark, so lift stays for stands",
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
    park = {r["species"]: r for r in csv.DictReader(open(data.file("storm1987_parkland.csv")))}
    lib = load("british15")
    hm = dict(zip(lib.names, lib.value("h_max")))
    tx = {"oak": "oak", "beech": "beech", "scots_pine": "pine"}
    parkland = {k: {"seen_root_pct": round(100 * float(r["root_failures"]) / float(r["trees"]), 1) if r["root_failures"] else None,
                    "at_0.9_hmax": round(100 * float(rates.storm_fall_lift(0.9 * hm[tx[k]], GUST, creg=rates.creg(tx[k]))), 1),
                    "at_22m": round(100 * float(rates.storm_fall_lift(22.0, GUST, creg=rates.creg(tx[k]))), 1)} for k, r in park.items()}
    gales = _gales(data)
    v = lift[GUST]
    return dict(value=v, unit="mean error, points of area", baseline=base, passed=v < base, n=len(seen),
                parts={"lift_41": lift[BAND[0]], "lift_51": lift[BAND[1]], "quine": quine, "anchored": anchored,
                       "parkland": parkland, "gales": gales, "lift_pct": [round(100 * float(x), 1) for x in rates.storm_fall_lift(h, GUST)]},
                note="baseline: the best single share for every class, fitted to the test itself, so generous")


PARK_GUST = 36.0  # m/s; Bulletin 97 p. 90 (Gibbs): "generally in the region of 70 knots" in the parkland zone
PARK_SIZE = {"oak": (22.0, 100.0, 20.0, 15.0), "beech": (26.0, 90.0, 18.0, 18.0), "scots_pine": (20.0, 55.0, 10.0, 8.0)}  # h, dbh, crown breadth, depth; assumed


def _stand_scores(file, *, interior=False, period=None, capped=False, digits=1, pine_hold=1.0):
    """Stage 3: ForestGALES' moment against Nicoll's anchorage. Stands: crown breadth = spacing, depth a third of height."""
    # A period model takes genus, height (m) and diameter (cm) by class.
    out = {}
    st = list(csv.DictReader(open(file("storm1987_pine_stands.csv"))))
    h, n, dbh = (np.array([float(r[k]) for r in st]) for k in ("top_height_m", "trees_ha", "mean_dbh_cm"))
    seen = np.array([float(r["area_blown_pct"]) for r in st])
    out["constant_mean"] = float(np.mean(np.abs(seen - seen.mean())))
    D = np.sqrt(1e4 / n)
    anchor = rates.anchorage(h, dbh, rates.CREG_A["pine"])
    # Fraction of ultimate anchorage at which repeated loading finishes a pine.
    anchor = anchor * pine_hold
    periods = period("pine", h, dbh) if callable(period) else period
    winds = (("lo", BAND[0], 1.8), ("mid", GUST, rates.GUST_MEAN), ("hi", BAND[1], 1.6))
    for key, share in (("stands", 1.0), ("stands_shelter", rates.shelter(h, float(np.mean(h))))):
        for name, gust, ratio in winds:
            u = gust / ratio
            moment = rates.stand_moment(h, D, D, h / 3, u * share, "pine", interior=interior, period=periods)
            if capped:
                moment = np.minimum(moment, rates.open_moment(h, D, h / 3, gust * share, "pine"))
            pct = 100 * np.asarray(rates.gales_fall(moment, anchor))
            out[f"{key}_{name}"] = float(np.mean(np.abs(pct - seen)))
            if name == "mid":
                out[f"{key}_pct"] = [round(float(x), digits) for x in pct]

    ca = list(csv.DictReader(open(file("carron1968_stands.csv"))))
    ca_all = list(csv.DictReader(open(file("carron1968.csv"))))
    h, n, dbh = (np.array([float(r[k]) for r in ca]) for k in ("height_mid_m", "trees_ha", "mean_dbh_cm"))
    D = np.sqrt(1e4 / n)
    nb = float(np.mean([(float(r["height_lo_m"]) + float(r["height_hi_m"])) / 2 for r in ca_all]))
    anchor = rates.anchorage(h, dbh, rates.CREG_REF)
    periods = period("spruce", h, dbh) if callable(period) else period
    for key, share in (("carron_pct", 1.0), ("carron_shelter_pct", rates.shelter(h, nb))):
        u = 38.0 * share
        moment = rates.stand_moment(h, D, D, h / 3, u, "spruce", interior=interior, period=periods)
        if capped:
            moment = np.minimum(moment, rates.open_moment(h, D, h / 3, u * rates.GUST_MEAN, "spruce"))
        out[key] = [round(100 * float(x), digits) for x in rates.gales_fall(moment, anchor)]
    return out


def _gales(data):
    out = _stand_scores(data.file)
    out.update(_park_scores())
    return out


def _park_scores(*, winter=False, pine_hold=1.0):
    out = {"park36_pct": {}, "park_pct": {}}
    for k, (hh, d, b, dep) in PARK_SIZE.items():
        tx = "pine" if k == "scots_pine" else k
        cr = rates.CREG_A.get(tx, rates.CREG_BROADLEAF)
        if tx == "pine":
            cr *= pine_hold
        drag = rates.WINTER_DRAG[tx] if winter else 1.0
        for key, gust in (("park36_pct", PARK_GUST), ("park_pct", GUST)):
            moment = rates.open_moment(hh, b, dep, gust, tx, drag_scale=drag)
            out[key][k] = round(100 * float(rates.gales_fall(moment, rates.anchorage(hh, d, cr))), 1)
    return out


if __name__ == "__main__":
    # Build storms only. Keep the original card score unchanged.
    import json
    from pathlib import Path

    directory = Path(__file__).parent / "data"
    for rule in ("gales", "gales_interior"):
        scores = _stand_scores(directory.joinpath, interior=rule == "gales_interior")
        print(rule, json.dumps(scores))
    for period in (3.4, rates.PULSE_PERIOD, 3.8):
        print("gales_pulse", period, json.dumps(_stand_scores(directory.joinpath, period=period)))
    print("pulse capped", json.dumps(_stand_scores(directory.joinpath, period=rates.PULSE_PERIOD, capped=True)))
    roots = _stand_scores(directory.joinpath, period=lambda _, h, d: rates.sway_period(h, d),
                          capped=True, pine_hold=rates.PINE_HOLD)
    print("gales_roots", json.dumps(roots), json.dumps(_park_scores(pine_hold=rates.PINE_HOLD)))
    print("open crowns", json.dumps(_park_scores()))
    print("open winter crowns", json.dumps(_park_scores(winter=True)))
