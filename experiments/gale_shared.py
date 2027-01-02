"""Building. Share root strength across successive rows before averaging losses."""

import numpy as np
from numpy.polynomial import chebyshev

from checks.c4_5b_felling import BAND, GUST, _park_scores
from experiments.gale_edge import probabilities
from experiments.gale_gaps import RESET, best, ceiling, gaps, lower_bound, stands
from experiments.gale_numbers import phi
from weald.processes import rates


def log_load(moment, anchor):
    with np.errstate(divide="ignore"):  # full shelter gives zero load
        return np.log(np.asarray(moment) / anchor)


def profiles(kind, classes, wind, ratio, nb, hold, finland=False):
    columns = []
    for stand in classes:
        share = float(rates.shelter(stand[0], nb)) if nb else 1.0
        _, inside, _, profile = probabilities(
            kind,
            [stand],
            wind * share,
            finland,
            ratio,
            matched_cap=True,
            pine_hold=hold,
            response=log_load,
        )
        columns.append(np.r_[profile[:10, 0], inside])
    return np.array(columns).T


def shared_files(load, shared, order=48):
    """Columns are stands. Last row gives the deep interior log(moment/anchor)."""
    if not 0 <= shared < rates.GALES_SIGMA:
        raise ValueError("shared SD must leave some tree variation")
    residual = np.sqrt(rates.GALES_SIGMA**2 - shared**2)
    z, weight = np.polynomial.hermite_e.hermegauss(order if shared else 1)
    prob = np.vectorize(phi)((load[:, :, None] - shared * z) / residual)
    p = prob.reshape(len(load), -1)
    # Each reset before the final row adds at most one power of its probability.
    # Integrate at n nodes for n rows, then recover the degree n-1 polynomial.
    nodes = chebyshev.chebpts1(len(load) - 1)
    losses = gaps(p[:-1], p[-1], (nodes + 1) / 2)
    means = losses.reshape(2, len(nodes), load.shape[1], len(z)) @ (
        weight / weight.sum()
    )
    coeff = chebyshev.chebfit(nodes, np.hstack(means), len(nodes) - 1)
    curve = chebyshev.chebval(2 * RESET - 1, coeff).T
    return np.stack(np.hsplit(curve, 2))


def recovery(load, gradual):
    if gradual:
        return load
    immediate = load.copy()
    immediate[1:] = load[-1]
    return immediate


def fit_ranges(pair, seen, carron):
    """Keep each upper spruce class within its two soil observations on a .01 grid."""
    start = RESET[::10, None]

    def grid(a, b):
        return a[::10, None] + start * (b - a)[::10, None]

    upper = grid(*carron)[:, :, 2:]
    ok = ((upper >= [0.37, 0.49, 0.62]) & (upper <= [0.52, 0.51, 0.70])).all(axis=2)
    errors = 100 * np.abs(grid(*pair) - seen).mean(axis=2)
    if ok.any():
        i, j = np.unravel_index(np.where(ok, errors, np.inf).argmin(), ok.shape)
        print(
            "ranges: reset, start, error, upper spruce",
            i / 100,
            j / 100,
            errors[i, j],
            upper[i, j],
        )


def main():
    pine, spruce, nb = stands()
    seen = np.array(pine)[:, -1]
    print(_park_scores())
    for shelter in (True, False):
        neighbour = np.mean(np.array(pine)[:, 0]) if shelter else None
        carron = profiles(
            "spruce", spruce, 38, rates.GUST_MEAN, nb if shelter else None, 1.0
        )
        for gradual in (False, True):
            print("shelter", shelter, "gradual", gradual)
            for sd in (0.0, 0.15):
                a, b = shared_files(recovery(carron, gradual), sd)
                limit = ceiling(a, b)
                for gust, ratio in (
                    (BAND[0], 1.8),
                    (GUST, rates.GUST_MEAN),
                    (BAND[1], 1.6),
                ):
                    for finland in (False, True):
                        for hold in (rates.PINE_HOLD, 0.86, 1.0):
                            load = profiles(
                                "pine",
                                pine,
                                gust / ratio,
                                ratio,
                                neighbour,
                                hold,
                                finland,
                            )
                            pair = shared_files(recovery(load, gradual), sd)
                            if shelter and gust == GUST and hold == rates.PINE_HOLD:
                                fit_ranges(pair, seen, (a, b))
                            err, i, g, pred = best(pair, seen, limit)
                            print(
                                sd,
                                gust,
                                finland,
                                hold,
                                "alone",
                                best(pair, seen)[0],
                                "bound",
                                round(100 * lower_bound(pair, seen, limit), 3),
                                "fit",
                                err,
                                i,
                                g,
                                pred,
                                np.round(100 * (a[i] + g * (b[i] - a[i])), 1),
                            )


if __name__ == "__main__":
    main()
