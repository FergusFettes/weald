"""Building #4. Constant water in Kaunisto C against the two Saarinen field trials."""
import numpy as np
from wet_seedlings import SAARINEN

from weald.processes import rates

# Kaunisto 75(2), tables 16 and 17. Final cm from seed, columns 10, 29, 47, 60 cm.
# Within each preparation, no fertiliser once, then increasing NPK and increasing PK.
HEIGHT = {
    "intact": [
        [9.8, 10, 6.3, 5], [17, 14.3, 8.8, 4.3], [19, 25.2, 6.3, 3.5], [38, 16, 4.5, 3.5],
        [14, 13, 10, 6], [19, 16.5, 13.3, 4.8], [20.2, 28.8, 11, 12],
    ],
    "prepared": [
        [8.3, 9.5, 6.3, 5.5], [32, 37.3, 22.3, 23.5], [39.5, 34.2, 28.3, 22.7], [43, 35.3, 24.5, 21],
        [25.8, 38.8, 24, 17], [29, 39.3, 31.5, 26.3], [26.3, 36, 32.5, 26.5],
    ],
}


def score(label, depths, heights):
    y = np.asarray(heights)
    seen = y / y[..., -1:]
    print(label, "flat, paired, steady")
    for curve in (None, "pine", "pine_steady"):
        v = np.ones(len(depths)) if curve is None else np.asarray(
            rates.seedling_wet(np.minimum(np.asarray(depths) / 100, rates.WET_CAP), rates.SEEDLING_WET[curve])
        )
        delta = v / v[-1] - seen
        print(curve, "RMSE", np.sqrt(np.mean(delta**2)).round(3), "bias", delta.mean().round(3))


if __name__ == "__main__":
    fit = np.mean([rows[0][0] / rows[0][1] for rows in HEIGHT.values()])
    assert round(fit, 2) == rates.SEEDLING_WET["pine_steady"][1][1]
    for name, rows in HEIGHT.items():
        score(name, [10, 29, 47, 60], rows)
        score(name + " fertilised wet pair", [10, 29], np.array(rows)[1:, :2])
    for name, rows in SAARINEN.items():
        d, h = np.array(rows).T
        score(name, d, h)
