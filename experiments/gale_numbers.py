"""Building. 1987's pine classes and Carron's spruce with every number of the gale's load measured and none fitted (gale_numbers.yaml). uv run python experiments/gale_numbers.py"""

import csv
import math
from pathlib import Path
from statistics import NormalDist

from weald.processes import rates

DATA = Path(__file__).parents[1] / "checks/data"
CARRY = 0.59  # Oliver & Mayhead 1974: hourly wind over a pine wood against open stations
PELTOLA = 3.589  # N m a (m cm2): uprooting moment over height x trunk squared, 44 pines (Peltola 2000)
LATVIA = 97.3e3  # N m a m3 of stem, 32 pines of 18 to 27 m (Seipulis 2026, tree-weighted here)
phi, inv = NormalDist().cdf, NormalDist().inv_cdf


def peak(x, far=5.0):
    """Largest over mean moment inside a wood, Gardiner 2000 equations 4 to 6; x is spacing over height."""
    x = min(max(x, 0.075), 0.45)
    top = 2.7193 * x - 0.061 + (0.9701 - 1.273 * x) * (1.1127 * x + 0.0311) ** far
    return top / (0.68 * x - 0.0385 + (0.4785 - 0.68 * x) * (1.7239 * x + 0.0316) ** far)


def load(h, n, u, kind):
    """The hour's largest moment before the step from 30 seconds to an hour, N m, on a mean wind u over the wood."""
    d = math.sqrt(1e4 / n)
    base = max(1.0611 * math.log(d / h) + 4.2, 1.0)  # stand_moment's own peak, taken out
    return float(rates.stand_moment(h, d, d, h / 3, u, kind)) / base / rates.F_CW * peak(d / h)


def rows(name, h, seen):
    for r in csv.DictReader(open(DATA / name)):
        yield float(r[h]), float(r["trees_ha"]), float(r["mean_dbh_cm"]), sum(float(r[s]) for s in seen) / len(seen) / 100


def main():
    pine = list(rows("storm1987_pine_stands.csv", "top_height_m", ["area_blown_pct"]))
    spruce = list(rows("carron1968_stands.csv", "height_mid_m", ["gley_peat_pct", "ironpan_brown_earth_pct"]))
    nicoll = lambda c: lambda h, d: float(rates.anchorage(h, d, c))  # noqa: E731
    finland = lambda h, d: PELTOLA * h * d * d  # noqa: E731
    latvia = lambda h, d: LATVIA * rates.STEM_FORM * math.pi / 4e4 * d * d * h  # noqa: E731
    print("anchorage at 20.9 m, 31.1 cm: Nicoll, Finland, Latvia, kNm:", [round(f(20.9, 31.1) / 1e3, 1) for f in (nicoll(146.4), finland, latvia)])
    pines, carron = ("pine", pine, "pine"), ("spruce", spruce, "spruce")
    for (name, stands, kind), winds, holds in ((pines, (41 / 1.8, 45 / 1.7, 51 / 1.6), {"Nicoll": nicoll(146.4), "Finland": finland}), (carron, (29.0, 31.0, 41.0), {"Nicoll": nicoll(rates.CREG_REF)})):
        print(f"\n{name}, heights {[s[0] for s in stands]}, seen % {[round(100 * s[3]) for s in stands]}")
        for who, hold in holds.items():
            for hour in (1.08, 1.28, 2.65):
                for u in winds:
                    r = [load(h, n, CARRY * u, kind) * hour / hold(h, d) for h, n, d, _ in stands]
                    short = [math.exp(rates.GALES_SIGMA * inv(min(max(s[3], 0.005), 0.995))) / x for s, x in zip(stands, r, strict=True)]
                    print(f"  {who:8} hour x{hour} station {u:4.1f} m/s: falls % {[round(100 * phi(math.log(x) / rates.GALES_SIGMA)) for x in r]}  load short by {[round(s, 1) for s in short]}")


if __name__ == "__main__":
    main()
