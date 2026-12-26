"""2.3 Share of stems from 7 cm that are under 20 cm in unmanaged reserves. Hülsmann et al. 2018's plots (Swiss and German reserves, unmanaged
for decades; plot figures from all living trees from 7 cm at the second inventory, p. 525) with at least 80 % of basal area in
taxa weald has. weald grows each plot's own taxa on its mean temperature and precipitation from bare ground, read from 300 to
500 years. Baseline: every plot given the build part's median."""

import numpy as np
from card2 import plots, score

COL = 2

CHECK = dict(
    id="2.3", mark="median error under the baseline's", data=["checks/data/odbl/hulsmann2018_plots.csv", "checks/data/odbl/hulsmann2018_parts.csv"],
    licence="derived from Hülsmann et al., EnviDat doi:10.16904/envidat.27, ODbL 1.0: share-alike on the database, credit the authors",
    kind="split", parts=["build"],  # test opens only on a named, frozen candidate, with the orchestrator's word
    expected="weald 0.05-0.25 against observed near 0.4; median absolute error 0.15-0.35, worse than the baseline (about 0.1); FAIL. Used twice: the pooled median of all 197 plots was read before this card (paper/gaps.md), and weald's "
             "SAPLING_D and STRESS_P_MEASURED come from the same trees.",
    levels=["standard"], minutes=2,
)


def run(level, data):
    med = float(np.median([float(r["share_7_20_recorded"]) for r in plots(data, "build") if r["share_7_20_recorded"]]))
    pairs = [(float(r["share_7_20_recorded"]), float(s[COL])) for r, s in score(data, data.part) if r["share_7_20_recorded"]]
    errs = [abs(s - o) for o, s in pairs]
    base = [abs(med - o) for o, s in pairs]
    v, b = float(np.median(errs)), float(np.median(base))
    return dict(value=v, unit="median absolute error", baseline=b, n=len(pairs), passed=bool(v < b),
                parts=dict(observed_median=float(np.median([o for o, _ in pairs])), weald_median=float(np.median([s for _, s in pairs]))),
                note="observed share from the recorded species only" if COL == 2 else "")
