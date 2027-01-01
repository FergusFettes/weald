"""Building #1/#9. Does the rule that kills shaded young trees decide which kinds own a wood, and how long ash waits?

Four arms on oak_first.py's bench, every kind's young at the middle of its own count, no gaps:
  preset  the preset's counted rule, young_p0 0.05 and young_m 10 (the soft end of an assumed range)
  hard    the same rule at young_p0 0.30, the other end of that range
  meas_hi as measured: ash and beech from Petritan 2007 (beech 12 % a year at 5 % light), oak from Kunstler 2005
  meas_lo the same with beech from Kunstler instead (2 % a year at 5 % light)
Only ash, beech and oak are measured: every other kind keeps the counted rule in the measured arms, so their rise there
is a consequence of whose deaths we know, not a finding. The drought loan stays as the preset has it (beech's slope lent).

uv run python experiments/young_shade_death.py run WOOD ARM SEED    (a file into ~/tmp/young-shade)
uv run python experiments/young_shade_death.py table [WOOD]
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import oak_first as O

O.OUT = Path(os.environ.get("OAK_OUT", Path.home() / "tmp/young-shade"))
ARMS = {"preset": {}, "hard": {"young_p0": 0.30},
        "meas_hi": {"young_shade": "measured", "young_beech": "high"},
        "meas_lo": {"young_shade": "measured", "young_beech": "low"}}
for name, over in ARMS.items():
    O.ARMS[name] = O.ARMS["middle"] | over
# oak's young at the number Fergus is choosing (0.0046, against the preset's 0.002): young_oak goes, so young_m2's oak is read
OAK46 = {k: v for k, v in O.ARMS["middle"].items() if k != "young_oak"} | {"young_m2": (*O.MIDDLE["young_m2"], ("oak", 0.0046))}
ARMS |= {"preset_oak46": {}, "meas_hi_oak46": ARMS["meas_hi"]}
for name in ("preset_oak46", "meas_hi_oak46"):
    O.ARMS[name] = OAK46 | ARMS[name]

if __name__ == "__main__":
    if sys.argv[1:2] == ["run"] and len(sys.argv) == 5:
        O.run(sys.argv[2], sys.argv[3], int(sys.argv[4]), O.YEARS)
    elif sys.argv[1:2] == ["table"]:
        for wood in (sys.argv[2:3] or ["lowland", "lakes"]):
            O.table((wood,))
    else:
        print(__doc__)
