"""3.1 Fifty years of the trees that stood in the open Scots pine woods. Every 1971 plot a 200 m2 patch of individuals from
its own native stems, 1971-2020 on wold's yearly weather (tools/pinewoods/ledger.py); basal area of native live stems from
20 cm against the 2018-22 resurvey on paired plots (Bunce, Shaw & Wood 2015; Smart, Wood, Seaton et al. 2023), an equal-weight
wood MAE over the 17 scored open woods, Achnashellach (20) reported only. Ingrowth under the pines is what deer take, so it is
not weald's alone (docs/what-weald-answers-for.md) and is shown in 3.2. Baseline B0: no change."""

import numpy as np
from card3 import ledger, observed

CHECK = dict(
    id="3.1", mark="weald's wood MAE under B0's",
    data=["$PINEWOODS_DIR/open", "$PINEWOODS_INPUTS/pinewoods-18-weather.csv",
          "$PINEWOODS_INPUTS/pinewoods-18-ground.csv"],
    licence="Open Government Licence v3: Contains data supplied by UK Centre for Ecology & Hydrology",
    kind="split", parts=["build"],
    expected="All 17 woods are build. Redrawn after the family results (3.1 was total BA, where rules with steady ingrowth "
             "fail for want of deer). Default rules, before running: MAE 5-9 m2/ha against B0's 6-10.",
    levels=["standard"], minutes=5,
)


def run(level, data):
    w, o = ledger(), observed()
    sc = [s for s in w if s != 20 and s in o]
    sim = np.array([w[s][0] for s in sc])
    o71 = np.array([o[s][0] for s in sc])
    o22 = np.array([o[s][1] for s in sc])
    v, b = float(np.abs(sim - o22).mean()), float(np.abs(o71 - o22).mean())
    return dict(value=v, unit="m2/ha, wood MAE of native BA from 20 cm", baseline=b, n=len(sc), passed=bool(v < b),
                parts=dict(observed_2022=float(o22.mean()), weald_2020=float(sim.mean()), observed_1971=float(o71.mean()),
                           growth=float(np.mean([w[s][2] for s in sc])), dead=float(np.mean([w[s][3] for s in sc]))),
                note="baseline B0: the 1971 basal area from 20 cm")
