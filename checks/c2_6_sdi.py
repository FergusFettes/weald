"""2.6 Stand density index in unmanaged reserves. SDI = N (Dq / 25)^1.605, stems a hectare from 7 cm brought to a Dq of 25 cm
along Reineke's line, so a stand that is only further along scores as dense as a younger one on the same line. Plots and
weald's runs as 2.1 (300-500 years from bare ground). Baseline: every plot given the build part's median SDI."""

import numpy as np
from card2 import plots, score

R = 1.605  # Reineke 1933's self-thinning slope


def sdi(n, dq):
    return n * (dq / 25) ** R


CHECK = dict(
    id="2.6", mark="median log error under the baseline's",
    data=["checks/data/odbl/hulsmann2018_plots.csv", "checks/data/odbl/hulsmann2018_parts.csv"],
    licence="derived from Hülsmann et al., EnviDat doi:10.16904/envidat.27, ODbL 1.0: share-alike on the database, credit the authors",
    kind="split", parts=["build"],  # test opens only on a named, frozen candidate, with the orchestrator's word
    expected="default rules: weald's SDI 0.5-0.8 of the reserves' (too few for the size as well as further along); median log "
             "error 0.3-0.6 against the baseline's 0.2-0.3; FAIL. Used twice as 2.1. One beech path at 8.5 C was seen before "
             "this forecast (about 130 stems at Dq 58).",
    levels=["standard"], minutes=2,
)


def run(level, data):
    med = float(np.median([sdi(float(r["stems_ha"]), float(r["dq_cm"])) for r in plots(data, "build")]))
    pairs = [(sdi(float(r["stems_ha"]), float(r["dq_cm"])), sdi(s[0], s[1])) for r, s in score(data, data.part)]
    v = float(np.median([abs(np.log(s / o)) for o, s in pairs]))
    b = float(np.median([abs(np.log(med / o)) for o, _ in pairs]))
    return dict(value=v, unit="median log error", baseline=b, n=len(pairs), passed=bool(v < b),
                parts=dict(ratio_median=float(np.median([s / o for o, s in pairs])), observed_median=float(np.median([o for o, _ in pairs])),
                           weald_median=float(np.median([s for _, s in pairs]))))
