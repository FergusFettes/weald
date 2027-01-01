"""Building #9. Does the lowland half of oak_number stand when the eleven lent kinds come off beech's drought slope?

The bench of oak_first.py is on thornthwaite, not the boxes' sun: DROUGHT_LINE_SETS counts oak, beech and pine there
(hard ends 1.28, 2.35, 1.50) and lends every other kind beech's 2.35. Growth is 1 - b (1 - moisture), and the lowland
bench sits at moisture about 0.90, so the eleven lose 23.5 % of growth where oak loses 12.8. This arm gives the eleven
oak's own 1.28 instead and asks whether oak's fall, and how much its young number moves, survive it.

uv run python experiments/oak_number_loan.py run OAK SEED   (OAK 0.002 | 0.0046; a file into ~/tmp/oak-number-loan)
uv run python experiments/oak_number_loan.py table
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import oak_counted as C  # noqa: E402
import oak_first as O  # noqa: E402

LENT = ("birch", "rowan", "aspen", "willow", "alder", "hazel", "juniper", "holly", "ash", "elm", "lime")  # every kind the set does not count
OAK_B = 1.28  # oak's own hard slope on thornthwaite, the bench's form
O.OUT = C.O.OUT = Path(os.environ.get("OAK_OUT", Path.home() / "tmp/oak-number-loan"))


def arm(oak):
    name = C.arm(oak, 0.11, 0)  # ash 0.11, beech 0.3, every other kind at its middle, no gaps: oak_number's lowland row
    O.ARMS[name] = O.ARMS[name] | {"drought_b": tuple((k, OAK_B) for k in LENT)}
    return name


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"] and len(sys.argv) == 4:
        O.run("lowland", arm(sys.argv[2]), int(sys.argv[3]), O.YEARS)
    elif sys.argv[1:2] == ["table"]:
        C.table()
    else:
        print(__doc__)
