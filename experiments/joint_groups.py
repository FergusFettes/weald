"""Building #29. Use the same groups for growth and annual seed pools."""
import sys

from seed_pools import grow, tell

if __name__ == "__main__":
    if sys.argv[1:] in (["pilot"], ["grow"]):
        grow(sys.argv[1] == "pilot", joint=True)
    elif len(sys.argv) == 3 and sys.argv[1] == "tell":
        tell(sys.argv[2], joint=True)
    else:
        sys.exit("pilot | grow | tell joint.npz")
