"""Building #11. Repeat the bank grid with the single-season entry bound."""
import sys

from flood_floor import run

if __name__ == "__main__":
    run("--small" in sys.argv, trial=True)
