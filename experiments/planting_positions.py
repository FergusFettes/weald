"""Building, #4. Pine and birch planted side by side on wet and dry ground (Nordin et al. 2023), beside weald's two ends for
birch seedlings on wet ground. See planting_positions.yaml.

uv run python experiments/planting_positions.py forecast     share of dry ground's height growth, by planting position"""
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


if __name__ == "__main__":
    {"forecast": forecast}[sys.argv[1]]()
