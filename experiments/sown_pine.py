"""Building #4. Fit the end of slow growth on one sown peat trial and score the other."""
import numpy as np
from wet_seedlings import SAARINEN

from weald.processes import rates

TRIALS = list(SAARINEN.values())
PLANTED = [(7, 5.5), (35, 12.3), (43, 13.5)]  # Pearson 2011 section 3.2.3


def error(rows, points):
    d, h = np.array(rows).T
    share = np.interp(d / 100, *zip(*points))
    return np.sqrt(np.mean((share / share[-1] - h / h[-1]) ** 2))


def ramp(cm):
    # Keep the surface prior and recover by the dry end of Pearson's entry rule.
    return ((cm / 100, 0.2), (0.35, 1.0))


def fit(trials):
    return min(range(21), key=lambda cm: np.mean([error(t, ramp(cm)) ** 2 for t in trials]))


if __name__ == "__main__":
    pooled = fit(TRIALS)
    assert ramp(pooled) == rates.SEEDLING_WET["pine_sown"]
    print("pooled onset cm", pooled)
    for i, trial in enumerate(TRIALS):
        cm = fit([TRIALS[1 - i]])
        print("trial", i + 1, "other trial onset cm", cm, "error", round(error(trial, ramp(cm)), 3))
    for trial in [*TRIALS, PLANTED]:
        print("flat, paired, pooled", [round(float(error(trial, points)), 3)
                                      for points in [((0, 1),), rates.SEEDLING_WET["pine"], ramp(pooled)]])

    from wet_seedlings import RULES, growth

    for rule in ("paired", "sown"):
        RULES[rule] = {"seedling_wet": rule}
        cm = growth(rule, [0.07, 0.17, 0.35, 0.43], 1)
        print(rule, "cm/year", {kind: values.round(2).tolist() for kind, values in cm.items()})
