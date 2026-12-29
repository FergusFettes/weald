"""Building, #4. Pine and birch planted side by side on wet and dry ground (Nordin et al. 2023), beside weald's two ends for
birch seedlings on wet ground. See planting_positions.yaml.

uv run python experiments/planting_positions.py forecast     share of dry ground's height growth, by planting position
uv run python experiments/planting_positions.py read         what was measured, and birch's fitted share at the surface"""
import sys

import numpy as np

from weald.processes import rates

# Height of the planting spot against the ground, m (p. 3), and the wet class of the map, water 0 to 0.5 m below the ground (p. 6)
OFFSET = {"depression": -0.22, "hinge": -0.11, "unscarified": 0.0, "mound": 0.12}
WET = np.linspace(0.0, 0.5, 501)


def share(points, position):
    """Mean share of best height growth over the wet class, water spread evenly over its 0 to 0.5 m (a guess)."""
    d = np.clip(WET + OFFSET[position], 0.0, rates.WET_CAP)
    return float(np.mean(rates.seedling_wet(d, points)))


def forecast():
    print("share of dry growth on wet ground:", *OFFSET, sep="\t")
    for name in ("pine", "birch_kind"):
        print(name, *(round(share(rates.SEEDLING_WET[name], k), 2) for k in OFFSET), sep="\t")


# Fig. 7, mm after three summers, from the drawn bars, about 5 mm either way; order of OFFSET. Classes: 0-0.5, 0.5-1, 1-2, over 2 m.
HEIGHT = {
    "pine": [[448, 671, 756, 765], [744, 756, 590, 770], [727, 683, 587, 779], [608, 631, 462, 593]],
    "birch": [[1120, 1190, 1330, 1120], [1208, 1221, 1018, 1022], [1138, 1117, 937, 799], [1035, 1040, 845, 840]],
}
STARTS = [(150, 400), (100, 300), (200, 500), (100, 500), (200, 300)]  # mm when planted, pine and birch: guesses, not printed


def read():
    print("growth on wet ground over dry (depression, hinge, unscarified, mound); mean of the first two; birch's over pine's")
    for start in STARTS:
        got = {}
        for (k, h), s in zip(HEIGHT.items(), start):
            g = np.array(h, float) - s
            got[k] = g[0] / g[2:].mean(0)
        low = {k: v[:2].mean() for k, v in got.items()}
        print(start, {k: v.round(2).tolist() for k, v in got.items()}, {k: round(float(v), 2) for k, v in low.items()}, round(float(low["birch"] / low["pine"]), 2))
        rel = {name: got["birch"][0] / got["pine"][0] / (1 if j is None else got["birch"][j] / got["pine"][j])
               for name, j in (("dry", None), ("hinge", 1), ("unscarified", 2), ("mound", 3))}
        print("   depression, birch's share over pine's, each against", {k: round(float(v), 2) for k, v in rel.items()})
    at = lambda b: share(((0.0, b), (0.117, 1.0)), "depression") / share(rates.SEEDLING_WET["pine"], "depression")  # noqa: E731
    print("birch's share at 0 m that gives 1.5, 1.65 and 1.8:", [round((r - at(0)) / (at(1) - at(0)), 2) for r in (1.5, 1.65, 1.8)])


if __name__ == "__main__":
    {"forecast": forecast, "read": read}[sys.argv[1]]()
