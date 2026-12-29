"""Building #11. Separate adult saturation deaths from the two entry limits."""
import sys

from flood_floor import run

if __name__ == "__main__":
    run("--small" in sys.argv, trial=True, separate=True)
