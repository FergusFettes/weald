"""2.4 Stems at the reserve's own size. The plots of 2.1; weald grown from bare ground on each plot's climate with its own
taxa, read the first year its stand's Dq from 7 cm reaches the plot's. Reserves left alone 50-100 years after management are
not weald's steady state, so the comparison is matched on size, not on time (the file has no first census to start from).
Baseline: a Reineke line, N = k Dq^-1.605, through the build part's median stems and Dq."""

import numpy as np
from card2 import matched, plots

CHECK = dict(
    id="2.4", mark="median log error of stems at the plot's Dq under the Reineke baseline's",
    data=["checks/data/odbl/hulsmann2018_plots.csv", "checks/data/odbl/hulsmann2018_parts.csv"],
    licence="derived from Hülsmann et al., EnviDat doi:10.16904/envidat.27, ODbL 1.0: share-alike on the database, credit the authors",
    kind="split", parts=["build"],  # test opens only on a named, frozen candidate, with the orchestrator's word
    expected="default rules: weald 0.5-0.8 of the observed stems at the same Dq (a third or so too few, after the orchestrator's "
             "Reineke sums); median log error 0.25-0.5 against the Reineke baseline's 0.2-0.35; FAIL. weald reaches the reserves' "
             "Dq at 40-120 years. Used twice as 2.1.",
    levels=["standard"], minutes=2,
)


def run(level, data):
    b = plots(data, "build")
    n0, d0 = np.median([float(r["stems_ha"]) for r in b]), np.median([float(r["dq_cm"]) for r in b])
    rows = matched(data, data.part)
    got = [(float(r["stems_ha"]), float(r["dq_cm"]), y, s) for r, y, s, _ in rows if y is not None]
    errs = [abs(np.log(s / o)) for o, _, _, s in got]
    base = [abs(np.log(n0 * (d / d0) ** -1.605 / o)) for o, d, _, _ in got]
    v, bl = float(np.median(errs)), float(np.median(base))
    return dict(value=v, unit="median log error", baseline=bl, n=len(got), passed=bool(v < bl),
                parts=dict(ratio_median=float(np.median([s / o for o, _, _, s in got])),
                           year_median=float(np.median([y for _, _, y, _ in got])), never_reached=len(rows) - len(got)))
