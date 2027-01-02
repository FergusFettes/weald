"""Building #115. Cross the starts and heritabilities from ash_tolerance.yaml in the closed wood.

uv run python experiments/ash_starts.py run DIRECTORY
"""
import sys
from pathlib import Path

STARTS = (0.01, 0.03, 0.05, 0.40)
H2 = (0.0, 0.2, 0.45)
SEEDS = (1, 2, 3)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        import ash_waiting as wood
        import jax

        print(jax.devices(), flush=True)
        wood.OUT = Path(sys.argv[2])
        wood.run("today", SEEDS, h2s=H2, starts=STARTS)
