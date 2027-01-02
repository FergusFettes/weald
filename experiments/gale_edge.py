"""Building. Can successive rows becoming a fresh edge account for the storm losses?"""

import numpy as np

from checks.c4_5b_felling import BAND, GUST, _park_scores
from experiments.gale_numbers import CARRY, PELTOLA, load, rows
from weald.processes import rates

HOUR = 1.28  # gale_numbers.yaml, 30 seconds to an hour


def exposure(x, distance):
    """Gardiner 2000 peak term at distance in heights, relative to five heights."""
    x = np.clip(x, 0.075, 0.45)

    def peak_at(y):
        return 2.7193 * x - 0.061 + (0.9701 - 1.273 * x) * (1.1127 * x + 0.0311) ** y

    return peak_at(distance) / peak_at(5)


def advance(inside, edge, count):
    """Expected share down a file of trees. Each fallen tree exposes the next."""
    if count < 1:
        raise ValueError("need at least one row")
    p = edge
    total = p.copy()
    for _ in range(1, count):
        p = inside + p * (edge - inside)
        total += p
    return total / count


def gradual(fall):
    """Track probabilities of zero, one, ... successive standing trees upwind."""
    state = np.ones_like(fall[:1])
    losses = []
    for i in range(len(fall)):
        down = state * fall[: i + 1]
        losses.append(down.sum(axis=0))
        state = np.vstack((losses[-1], state - down))
    return np.mean(losses, axis=0)


def probabilities(kind, stands, wind, finland=False, ratio=rates.GUST_MEAN, *, matched_cap=False, pine_hold=1.0, response=rates.gales_fall):
    h, n, dbh, seen = np.array(stands).T
    spacing = np.sqrt(1e4 / n)
    peak = (
        np.array([load(a, b, wind * CARRY, kind) for a, b in zip(h, n, strict=True)])
        * HOUR
    )
    cap = rates.open_moment(h, spacing, h / 3, wind * ratio, kind)
    c = rates.CREG_A["pine"] if kind == "pine" else rates.CREG_REF
    anchor = PELTOLA * h * dbh**2 if finland else rates.anchorage(h, dbh, c)

    if matched_cap:
        # Match the tunnel load by removing crown weight from the cap too.
        cap = cap / rates.F_CW
    if kind == "pine":
        anchor = anchor * pine_hold

    def fall(distance):
        return np.asarray(
            response(
                np.minimum(cap, peak * exposure(spacing / h, distance)), anchor
            )
        )

    return (
        seen,
        fall(5),
        fall(0),
        fall(np.minimum(5, np.arange(100)[:, None] * spacing / h)),
    )


def score(kind, stands, wind, finland=False, ratio=rates.GUST_MEAN, *, matched_cap=False, pine_hold=1.0):
    seen, inside, edge, profile = probabilities(kind, stands, wind, finland, ratio, matched_cap=matched_cap, pine_hold=pine_hold)
    # Even allowing a separate exposure for every class cannot beat this.
    bound = np.maximum.reduce([inside - seen, seen - edge, np.zeros_like(seen)])
    print(
        kind,
        wind,
        "Finland" if finland else "Nicoll",
        "error lower bound",
        round(100 * bound.mean(), 2),
    )
    for label, p in [
        ("inside", inside),
        ("edge", edge),
        ("advance", advance(inside, edge, 10)),
        ("gradual", gradual(profile[:10])),
        ("gradual100", gradual(profile)),
    ]:
        print(label, np.round(100 * p, 1), round(100 * np.abs(p - seen).mean(), 2))


if __name__ == "__main__":
    pine = list(rows("storm1987_pine_stands.csv", "top_height_m", ["area_blown_pct"]))
    spruce = list(
        rows(
            "carron1968_stands.csv",
            "height_mid_m",
            ["gley_peat_pct", "ironpan_brown_earth_pct"],
        )
    )
    for gust, ratio in ((BAND[0], 1.8), (GUST, rates.GUST_MEAN), (BAND[1], 1.6)):
        for alternative in (False, True):
            score("pine", pine, gust / ratio, alternative, ratio)
    for u in (29, 30, 31, 38, 41):
        score("spruce", spruce, u)
    print(_park_scores())
    # For fixed wind, adding rows can only lower the average.
    for wind in (29, 30, 31, 38, 41):
        _, inside, edge, profile = probabilities("spruce", spruce, wind)
        for count in (1, 2, 3, 10, 30, 100):
            p = advance(inside, edge, count)
            print(
                wind,
                count,
                "8.25 and 11.25 m",
                np.round(100 * p[[2, 4]], 2),
                "gradual",
                np.round(100 * gradual(profile[:count])[[2, 4]], 2),
            )
    print("Full strength, matched cap")
    for alternative in (False, True):
        score("pine", pine, GUST / rates.GUST_MEAN, alternative, matched_cap=True)
    print("First damage in pine, no extra sway, matched cap")
    for gust, ratio in ((BAND[0], 1.8), (GUST, rates.GUST_MEAN), (BAND[1], 1.6)):
        for alternative in (False, True):
            score("pine", pine, gust / ratio, alternative, ratio, matched_cap=True, pine_hold=rates.PINE_HOLD)
    for u in (29, 30, 31, 38):
        score("spruce", spruce, u, matched_cap=True)
