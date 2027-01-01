"""Building #9. Does the lowland half of oak_number stand when the eleven lent kinds come off beech's drought slope?

The bench of oak_first.py is on thornthwaite, not the boxes' sun: DROUGHT_LINE_SETS counts oak, beech and pine there
(hard ends 1.28, 2.35, 1.50) and lends every other kind beech's 2.35. Growth is 1 - b (1 - moisture), and the lowland
bench sits at moisture about 0.90, so the eleven lose 23.5 % of growth where oak loses 12.8. This arm gives the eleven
oak's own 1.28 instead and asks whether oak's fall, and how much its young number moves, survive it.

uv run python experiments/oak_number_loan.py run OAK SEED [gaps]   (OAK 0.002 | 0.0046; gaps: felling as gaps_low, with ash dieback from year 150)
uv run python experiments/oak_number_loan.py table
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import oak_counted as C
import oak_first as O

LENT = ("birch", "rowan", "aspen", "willow", "alder", "hazel", "juniper", "holly", "ash", "elm", "lime")  # every kind the set does not count
OAK_B = 1.28  # oak's own hard slope on thornthwaite, the bench's form
O.OUT = C.O.OUT = Path(os.environ.get("OAK_OUT", Path.home() / "tmp/oak-number-loan"))


def arm(oak, gaps=0):
    """oak_number's lowland row — ash 0.11, beech 0.3, every other kind at its middle — with the eleven on oak's slope."""
    name = C.arm(oak, 0.11, gaps)
    loan = {"drought_b": tuple((k, OAK_B) for k in LENT)}
    O.ARMS[name] = O.ARMS[name] | loan
    if not gaps:
        return name, None
    sick = C.dieback(name)
    O.ARMS[sick] = O.ARMS[sick] | loan
    return name, sick


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"] and len(sys.argv) in (4, 5):
        name, sick = arm(sys.argv[2], 1 if sys.argv[4:5] == ["gaps"] else 0)
        O.run("lowland", name, int(sys.argv[3]), O.YEARS, then=(C.ILL_FROM, sick) if sick else None, name=sick)
    elif sys.argv[1:2] == ["table"]:
        C.table()
    else:
        print(__doc__)
