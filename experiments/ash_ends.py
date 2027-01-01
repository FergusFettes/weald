"""Building #115. The ash work again at the other two young ends (ash_ends.yaml).

Every ash_tolerance and ash_waiting run stood on the preset's high end, where ash's young is 0.52 a m2 of ripe crown,
the top of its count; its middle is 0.11 and its low end 0.026, and Swedish woods with the parents counted say 0.025 to
0.09 (one-ruler.md, young-in-gaps-1.md). Those counts do not say which end is right: they are from standing woods, so
shade is in them already, where weald's number is for open ground and the light door is applied after it. This runs the
main case at all three ends, with the wood grown under its own end as well: closed wood, today's seedling rule,
heritability 0 and 0.45, three seeds, 4,096 slots.

uv run python experiments/ash_ends.py run high|middle|low SEED...
uv run python experiments/ash_ends.py table
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import ash_waiting as W

ENDS = {"high": {}, "middle": {"young_end": "middle"}, "low": {"young_end": "low"}}
W.RULES.update(ENDS)
W.OUT = Path.home() / "tmp/ash-ends/runs"

if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["run"] and a[1] in ENDS:
        W.run(a[1], [int(s) for s in a[2:]])
    elif a[:1] == ["table"]:
        W.table()
    else:
        print(__doc__)
