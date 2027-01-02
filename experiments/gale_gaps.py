"""Building. Partial gaps before and during a gale. Run as experiments.gale_gaps."""

import csv
from unittest.mock import patch

import numpy as np

from checks.c4_5b_felling import BAND, GUST, _park_scores
from experiments.gale_edge import probabilities
from experiments.gale_numbers import DATA, rows
from weald.processes import rates


def gaps(profile, inside, reset):
    """Mean losses for files starting inside and at an edge, for each reset chance.

    State i is i spacings since the last effective gap. A fall too narrow
    to open a gap counts as another spacing. Last state is deep interior.
    """
    reset = np.asarray(reset)[:, None]
    state = np.zeros((len(profile) + 1, 2, len(reset), len(inside)))
    state[-1, 0] = 1
    state[0, 1] = 1
    hazard = np.vstack((profile, inside))[:, None, None, :]
    total = np.zeros_like(state[0])
    for _ in profile:
        down = state * hazard
        total += down.sum(axis=0)
        intact = state - down * reset
        state[1:] = intact[:-1]
        state[-1] += intact[-1]
        state[0] = down.sum(axis=0) * reset
    return total / len(profile)


def files(kind, stands, wind, ratio, neighbours, hold, gradual):
    profiles = []
    for stand in stands:
        share = float(rates.shelter(stand[0], neighbours)) if neighbours else 1.0
        _, inside, _, profile = probabilities(
            kind, [stand], wind * share, ratio=ratio, matched_cap=True, pine_hold=hold
        )
        if not gradual:
            profile = profile.copy()
            profile[1:] = inside
        profiles.append(np.r_[profile[:10, 0], inside])
    p = np.array(profiles).T
    return gaps(p[:-1], p[-1], RESET)


RESET = np.linspace(0, 1, 1001)


def best(pair, seen, limit=1.0):
    """At fixed reset the absolute error is piecewise linear in initial gap share."""
    a, b = pair
    delta = b - a
    knots = np.divide(seen - a, delta, out=np.zeros_like(a), where=delta > 0)
    shares = np.clip(
        np.column_stack((np.zeros(len(a)), knots, np.ones(len(a)))),
        0,
        np.asarray(limit).reshape(-1, 1),
    )
    pred = a[:, None] + shares[:, :, None] * delta[:, None]
    error = np.abs(pred - seen).mean(axis=2)
    error[np.asarray(limit) < 0] = np.inf
    i, j = np.unravel_index(error.argmin(), error.shape)
    return (
        round(float(100 * error[i, j]), 3),
        int(i),
        round(float(shares[i, j]), 4),
        np.round(100 * pred[i, j], 1),
    )


def lower_bound(pair, seen, limit):
    """Bound errors throughout each reset interval, including between grid points."""
    a, b = pair
    # Left endpoint permits the most initial gaps, right gives most falls.
    upper = a[1:] + limit[:-1, None] * (b[1:] - a[1:])
    short = np.maximum(0, seen - upper)
    return short[limit[:-1] >= 0].mean(axis=1).min()


def ceiling(a, b):
    """Allow all three upper classes to reach the highest soil score."""
    return np.minimum(1, ((0.70 - a[:, 2:]) / (b[:, 2:] - a[:, 2:])).min(axis=1))


def scatter(pine, spruce, nb, seen, gradual):
    # Nicoll Fig. 3 range recorded alongside GALES_SIGMA. The stand check
    # calls gales_fall eagerly, so this changes both species together.
    for sd in np.linspace(0.20, 0.35, 16):
        with patch.object(rates, "GALES_SIGMA", float(sd)):
            limit = ceiling(
                *files("spruce", spruce, 38, rates.GUST_MEAN, nb, 1.0, gradual)
            )
            pair = files(
                "pine",
                pine,
                GUST / rates.GUST_MEAN,
                rates.GUST_MEAN,
                np.mean(np.array(pine)[:, 0]),
                rates.PINE_HOLD,
                gradual,
            )
            print(
                "scatter",
                round(float(sd), 2),
                "bound",
                100 * lower_bound(pair, seen, limit),
                "best",
                best(pair, seen, limit)[0],
            )


def stands():
    pine = list(rows("storm1987_pine_stands.csv", "top_height_m", ["area_blown_pct"]))
    spruce = list(
        rows(
            "carron1968_stands.csv",
            "height_mid_m",
            ["gley_peat_pct", "ironpan_brown_earth_pct"],
        )
    )
    with (DATA / "carron1968.csv").open() as f:
        nb = np.mean(
            [
                (float(r["height_lo_m"]) + float(r["height_hi_m"])) / 2
                for r in csv.DictReader(f)
            ]
        )
    return pine, spruce, nb


def main():
    pine, spruce, nb = stands()
    seen = np.array(pine)[:, -1]
    print(_park_scores())
    print(
        "Pine: hold, gust, then error in points, reset per thousand, initial gap share, losses (%)"
    )
    for gradual in (False, True):
        scatter(pine, spruce, nb, seen, gradual)
        for sheltered in (False, True):
            print("gradual", gradual, "sheltered", sheltered)
            for wind in (29, 30, 31, 38, 41):
                a, b = files(
                    "spruce",
                    spruce,
                    wind,
                    rates.GUST_MEAN,
                    nb if sheltered else None,
                    1.0,
                    gradual,
                )
                limit = ceiling(a, b)
                if wind == 38:
                    card = a, b, limit
                high = a + limit[:, None] * (b - a)
                print(
                    wind, "max 8.25", round(100 * high[limit >= 0, 2].max(initial=0), 2)
                )
            a, b, limit = card
            for hold in (1.0, 0.86, rates.PINE_HOLD):
                for gust, ratio in (
                    (BAND[0], 1.8),
                    (GUST, rates.GUST_MEAN),
                    (BAND[1], 1.6),
                ):
                    pair = files(
                        "pine",
                        pine,
                        gust / ratio,
                        ratio,
                        np.mean(np.array(pine)[:, 0]) if sheltered else None,
                        hold,
                        gradual,
                    )
                    if hold == rates.PINE_HOLD and gust == GUST:
                        print("lower bound", 100 * lower_bound(pair, seen, limit))
                        _, i, g, _ = best(pair, seen, limit)
                        print(
                            "Carron near optimum",
                            np.round(100 * (a[i] + g * (b[i] - a[i])), 1),
                        )
                    print(
                        hold,
                        gust,
                        best(pair, seen),
                        "ceiling only",
                        best(pair, seen, limit),
                    )


if __name__ == "__main__":
    main()
