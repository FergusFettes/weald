"""3.2 Ingrowth in the open Scots pine woods, shown as coupled: basal area of native live stems 5-20 cm in 2018-22 against
weald's in 2020, and the ledger's ingrowth (stems reaching 5 cm). Seedlings under these pines are what deer take, so this
is never a mark for weald alone (docs/what-weald-answers-for.md)."""

import numpy as np
from card3 import ledger, observed

CHECK = dict(
    id="3.2", mark="reported only: coupled with browsing",
    data=["$PINEWOODS_DIR/open", "$PINEWOODS_INPUTS/pinewoods-18-weather.csv",
          "$PINEWOODS_INPUTS/pinewoods-18-ground.csv"],
    licence="Open Government Licence v3: Contains data supplied by UK Centre for Ecology & Hydrology",
    kind="look", levels=["standard"], minutes=5,
    expected="weald without deer above the woods' small-stem basal area",
)


def run(level, data):
    w, o = ledger(), observed()
    sc = [s for s in w if s != 20 and s in o]
    sim, o22 = np.array([w[s][1] for s in sc]), np.array([o[s][3] for s in sc])
    return dict(value=float(sim.mean()), unit="m2/ha, native BA 5-20 cm, weald 2020", baseline=float(o22.mean()), n=len(sc),
                passed=None, parts=dict(observed_1971=float(np.mean([o[s][2] for s in sc])),
                                        ingrowth=float(np.mean([w[s][4] for s in sc]))))
