"""Building. Which rule kills young oaks and hazels, and at what size (sapling_death.yaml)?

run as experiments/night_hazel_oak.py, with --arm base|sap_009|sap_0049 and --count under|over; count FOLDER prints the table.
--count tells one band's deaths apart by lending them columns this preset leaves empty; it changes no rate."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import night_hazel_oak as night

night.ARMS |= {"sap_009": ({}, {"stress_p_sapling": 0.09}, ()), "sap_0049": ({}, {"stress_p_sapling": 0.049}, ())}
TOP = 20.0  # cm
PARTS = {"shade rule": "drought", "slow by R": "disease", "slow by width alone": "browsed"}  # what is counted: the column lent
SHOW = ("hazel", "oak", "lime", "elm", "ash", "beech", "birch", "alder")


def split(r, band):
    """Tell apart the slow deaths of one band, under SAPLING_D or from it to TOP. R under SAPLING_D is growth's cut with the light part out, as the model judges it."""
    from weald.core import model as core
    from weald.processes import rates

    lo, hi = (0.0, rates.SAPLING_D) if band == "under" else (rates.SAPLING_D, TOP)
    inside = lambda drv: (drv["dbh"] >= lo) & (drv["dbh"] < hi)  # noqa: E731
    by_r = lambda R, p: (p["_R_out"] if band == "under" else R) < rates.STRESS_R  # noqa: E731
    fns = dict(zip(r.model.cfg.mortality, r.model.mort))
    slow, shade = fns["slow_growth_forclim"], fns["shade_young"]
    new = {
        "slow_growth_forclim": (lambda R, d, p: slow(R, d, p) * ~inside(d), "slow"),
        "shade_young": (lambda R, d, p: shade(R, d, p) * ~inside(d), "slow"),
        "count_shade": (lambda R, d, p: shade(R, d, p) * inside(d), PARTS["shade rule"]),
        "count_r": (lambda R, d, p: slow(R, d, p) * (inside(d) & by_r(R, p)), PARTS["slow by R"]),
        "count_width": (lambda R, d, p: slow(R, d, p) * (inside(d) & ~by_r(R, p)), PARTS["slow by width alone"]),
    }
    names = tuple(n for n in r.model.cfg.mortality if n not in new) + tuple(new)
    for n, (fn, cause) in new.items():
        if n not in fns:  # a check builds the model again by its rules' names
            rates.register("mortality", n, src="a count, no rule of its own")(fn)
        core.CAUSE_OF[n] = cause
        rates.STUMP_LEFT.setdefault(n, 0.0)
    r.model.mort = [new[n][0] if n in new else fns[n] for n in names]
    r.model.cfg = replace(r.model.cfg, mortality=names)


def count(folder):
    from weald.core.model import CAUSES

    runs = {b: np.load(Path(folder) / f"count_{b}" / "book.npz") for b in ("under", "over")}
    names = [str(t) for t in runs["under"]["taxa"]]
    flow = [str(f) for f in runs["under"]["flow"]]
    for a, b in ((0, 300), (300, 1000)):
        print(f"\nyears {a} to {b}: deaths a hectare a year past 1.3 m, then % of them: under 4 cm by the shade rule, slow by R, slow by width alone | 4 to 20 cm, the same | the rest | recruits a hectare a year | the counted run's recruits")
        for k in SHOW:
            i = names.index(k)
            tot = {n: {c: sum(z[f"flows_{y}"][flow.index(c), i] for y in range(a + 100, b + 1, 100)) / (b - a) / 1e4 for c in (*CAUSES, "recruits")} for n, z in runs.items()}
            every = {n: sum(t[c] for c in CAUSES) for n, t in tot.items()}
            pc = {n: [100 * tot[n][c] / max(every[n], 1e-12) for c in PARTS.values()] for n in runs}
            print(f"  {k:6s} {every['under']:8.3f} | " + " ".join(f"{v:5.1f}" for v in pc["under"]) + " | " + " ".join(f"{v:5.1f}" for v in pc["over"]) + f" | {100 - sum(pc['under']) - sum(pc['over']):5.1f} | {tot['under']['recruits']:8.3f} | {tot['over']['recruits']:8.3f}")


def main():
    if sys.argv[1] == "count":
        return count(sys.argv[2])
    if "--count" in sys.argv:
        i = sys.argv.index("--count")
        band = sys.argv[i + 1]
        del sys.argv[i : i + 2]
        was = night.knock_out

        def both(r, names, which):
            was(r, names, which)
            split(r, band)

        night.knock_out = both
    night.main()


if __name__ == "__main__":
    main()
