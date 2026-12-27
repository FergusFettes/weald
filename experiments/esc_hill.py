"""Building. Run under each revision with uv run --with matplotlib python experiments/esc_hill.py."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from picture import SITES, Ground, SyntheticGround, grow

# The made-up Rannoch stand in picture, cooled uphill as in bench_box/mix_cell.py.
# Hold wind and seed supply fixed so trees can reach every band.
base, wind, _ = SITES["rannoch"]
kinds = ["pine", "birch", "oak", "ash", "elm", "hazel"]
metres = np.arange(200, 901, 100)
sites = [base | {"t_mean": base["t_mean"] - 0.006 * (z - 200)} for z in metres]
for seed in (1, 2, 3):
    ground = Ground(SyntheticGround.sites(sites, patches=2, cell_m=100.0), kinds, wind, seed, keep=[1])
    look = grow(ground, kinds, 100, "low", seed, 0, "bare")[-1]
    # Highest band with a tree at least 5 m tall in either patch, and
    # shares of trunk area across the whole strip (equal land areas).
    tall = ((look["h"] >= 5) & (look["stems"] > 0)).reshape(len(metres), -1).any(1)
    ba = look["ba"].sum((0, 1, 2))
    print(seed, metres[tall], dict(zip(look["kinds"], (100 * ba / ba.sum()).round(3).tolist())), flush=True)
