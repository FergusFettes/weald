"""2.5 Share of stems 7-20 cm at the reserve's own size, read as 2.4. Baseline: every plot given the build part's median share."""

import numpy as np
from card2 import matched, plots

CHECK = dict(
    id="2.5", mark="median absolute error under the baseline's",
    data=["checks/data/odbl/hulsmann2018_plots.csv", "checks/data/odbl/hulsmann2018_parts.csv"],
    licence="derived from Hülsmann et al., EnviDat doi:10.16904/envidat.27, ODbL 1.0: share-alike on the database, credit the authors",
    kind="split", parts=["build"],  # test opens only on a named, frozen candidate, with the orchestrator's word
    expected="default rules: weald's share 0.3-0.5 at matched Dq, closer than at 300-500 years; error 0.12-0.22 against the "
             "baseline's 0.2; PASS, weakly. Observed share from the recorded species only.",
    levels=["standard"], minutes=2,
)


def run(level, data):
    med = float(np.median([float(r["share_7_20_recorded"]) for r in plots(data, "build") if r["share_7_20_recorded"]]))
    got = [(float(r["share_7_20_recorded"]), sh) for r, y, _, sh in matched(data, data.part) if y is not None and r["share_7_20_recorded"]]
    v = float(np.median([abs(s - o) for o, s in got]))
    b = float(np.median([abs(med - o) for o, _ in got]))
    return dict(value=v, unit="median absolute error", baseline=b, n=len(got), passed=bool(v < b),
                parts=dict(observed_median=float(np.median([o for o, _ in got])), weald_median=float(np.median([s for _, s in got]))))
