"""Card 2's build reserves grown under the 'boxes' preset beside the default, and read as checks 2.1, 2.2 and 2.6 read them, with trunk area by leading kind.

uv run python experiments/reserve_boxes.py grow OUT.jsonl [workers [arms whose name holds this]]   a line a plot, arm and seed: (year, stems, dq, share under 20 cm, trunk area by kind) each 25 years
uv run python experiments/reserve_boxes.py tell OUT.jsonl             the tables

Build reserves only. Contains information from Hülsmann et al.'s calibration data, EnviDat doi:10.16904/envidat.27, ODbL 1.0 (checks/data/odbl/README.md)."""

import json
import multiprocessing
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "checks"))
SEEDS, AT = (1, 2, 3), tuple(range(25, 501, 25))
ENDS = [(y, s) for y in ("low", "high") for s in ("hill", "lowland")]
ARMS = {"default": {}} | {f"boxes {y} {s}": dict(rules="boxes", young_end=y, seedling_end=s) for y, s in ENDS}
MID = dict(rules="boxes", young_end="low", seedling_end="lowland")  # the arm the stand-ins are moved on
ARMS |= {"no gales": MID | {"changes": {"disturbance": "none"}}, "windier": MID | {"wind": {"dams": 14.0, "share": 0.9, "gust": 40.0}}}
SITE = {" swing": {"t_amp": 9.0}, " swing thin": {"t_amp": 9.0, "soil_depth": 0.3}}  # GUESSES: an inland year in place of the card's 6 degrees, and 0.3 m of soil in place of 1 m
ARMS |= {a + k: rules for k in SITE for a, rules in (("default", {}), ("low lowland", MID))}
TRIES = {"birchleaf": {"leaf_stem": "forrester2017_birch"}, "foot": {"light_foot": "high"}, "foot birchleaf": {"light_foot": "high", "leaf_stem": "forrester2017_birch"}}  # experiments/light_foot.yaml
ARMS |= {f"{k}: boxes {y} {s}": dict(rules="boxes", young_end=y, seedling_end=s, changes=c) for k, c in TRIES.items()
         for y, s in (("low", "lowland"), ("high", "hill"))}
LEAD = {("Pfynwald", "1"): "pine", ("Pfynwald", "2"): "pine", ("Vorm Stein", "3"): "pine", ("Weidel", "1"): "pine", ("Thurspitz", "2"): "ash"}  # the rest beech: tools/hulsmann_plots.py --lead


def job(a):
    arm, seed, r = a
    import card2

    from weald.processes.rates import old_oak
    taxa = r["taxa"].split(";")
    site = next((v for k, v in SITE.items() if arm.endswith(k)), {})
    rules = dict(ARMS[arm])
    if rules:  # oak, and birch's leaf unless the arm names it, as the stored runs had it
        rules["changes"] = {"leaf_stem": "off"} | rules.get("changes", {}) | old_oak(rules["young_end"], taxa)
    t = card2.looks(taxa, [{"t_mean": float(r["t_mean"]), "precip": float(r["precip"])} | site], AT, seed, **rules)[0]
    return {"arm": arm, "seed": seed, "reserve": r["reserve"], "plot": r["plot"], "taxa": taxa, "looks": t.round(3).tolist()}


def build():
    import card2

    from weald.cards import Data
    return card2.plots(Data(ROOT / "checks/data", "build"), "build")


def pin(count):
    """Two cores for each worker, before jax starts a thread for every core it sees (Linux)."""
    with count.get_lock():
        i, count.value = count.value, count.value + 1
    cores = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cores[2 * i % len(cores)], cores[(2 * i + 1) % len(cores)]})


def grow(out, workers, only=""):
    jobs = [(arm, s, r) for arm in ARMS if only in arm for s in SEEDS for r in build()]
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=ctx, initializer=pin, initargs=(ctx.Value("i", 0),)) as ex, open(out, "w") as f:
        for x in ex.map(job, jobs):
            f.write(json.dumps(x) + "\n")
            f.flush()


def tell(out):
    from c2_6_sdi import sdi
    from card2 import READ
    seen = {(r["reserve"], r["plot"]): r for r in build()}
    keys = sorted(seen)
    lead = np.array([LEAD.get(k, "beech") for k in keys])
    o = np.array([[float(seen[k][c]) for c in ("stems_ha", "dq_cm", "ba_m2_ha")] for k in keys])
    o = np.column_stack([o[:, :2], sdi(o[:, 0], o[:, 1]), o[:, 2]])  # stems, dq, sdi, trunk area
    runs = defaultdict(dict)
    for ln in open(out):
        x = json.loads(ln)
        runs[x["arm"], x["seed"]][x["reserve"], x["plot"]] = np.array(x["looks"])

    def read(run, years):
        """A row a plot: stems, dq, sdi, trunk area; means over the years, sdi from the mean stems and dq, as check 2.6."""
        w = np.array([run[k][np.isin(run[k][:, 0], years), :4].mean(0) for k in keys])
        return np.column_stack([w[:, 1:3], sdi(w[:, 1], w[:, 2]), [run[k][np.isin(run[k][:, 0], years)][:, 4:].sum(1).mean() for k in keys]])

    names = ("stems", "dq", "sdi", "area")
    err = lambda w: np.median(np.abs(np.log(np.maximum(w, 1e-9) / o)), 0)  # noqa: E731
    print("observed medians", dict(zip(names, np.median(o, 0).round(1).tolist())), "baseline error", dict(zip(names, err(np.median(o, 0)).round(3).tolist())))
    arms = [a for a in ARMS if (a, SEEDS[0]) in runs]
    ref = {s: err(read(runs["default", s], READ)) for s in SEEDS}
    for a in arms:
        w = {s: read(runs[a, s], READ) for s in SEEDS}
        print(f"\n{a}: years 300-500, a value a seed")
        for j, n in enumerate(names):
            print(f"  {n:5s} median {[round(float(np.median(w[s][:, j])), 1) for s in SEEDS]} ratio {[round(float(np.median(w[s][:, j] / o[:, j])), 2) for s in SEEDS]}"
                  f" error {[round(float(err(w[s])[j]), 3) for s in SEEDS]} less default's {[round(float(err(w[s])[j] - ref[s][j]), 3) for s in SEEDS]}")
        for k in ("beech", "pine", "ash"):
            i = lead == k
            print(f"  {k:5s} n={i.sum()} observed", dict(zip(names, np.median(o[i], 0).round(1).tolist())), "weald", {n: [round(float(np.median(w[s][i, j])), 1) for s in SEEDS] for j, n in enumerate(names)},
                  "over measured area on", [int((w[s][i, 3] > o[i, 3]).sum()) for s in SEEDS])
        print("  by year, all plots, mean of seeds of the median: " + "; ".join(
            f"{y}: " + " ".join(f"{v:.0f}" for v in np.mean([np.median(read(runs[a, s], [y]), 0) for s in SEEDS], 0)) for y in (50, 75, 100, 150, 200, 300, 400, 500)))
    print("\ntrunk area over measured: each reserve's median plot, then the median reserve (lowest to highest), a value a seed")
    places = np.array([k[0] for k in keys])
    for a in arms:
        for when, years in (("300-500", READ), ("75-100", (75, 100))):
            for kind in ("beech", "pine"):
                ratios = [[np.median((read(runs[a, s], years)[:, 3] / o[:, 3])[(places == p) & (lead == kind)]) for p in sorted(set(places[lead == kind]))] for s in SEEDS]
                print(f"  {a:18s} {when:8s} {kind:5s} n={len(ratios[0])} " + "; ".join(f"{np.median(r):.2f} ({min(r):.2f}-{max(r):.2f})" for r in ratios))
    print("\nthe measured leading kind's share of weald's trunk area on the pine and ash plots, years 300-500")
    for k in (k for k in keys if k in LEAD):
        j = seen[k]["taxa"].split(";").index(LEAD[k])
        ba = {a: sum(runs[a, s][k][np.isin(runs[a, s][k][:, 0], READ), 4:].sum(0) for s in SEEDS) for a in arms}
        print(" ", *k, LEAD[k], " | ".join(f"{a} {ba[a][j] / max(ba[a].sum(), 1e-9):.2f}" for a in arms))
    print("\nplot, lead, observed area and sdi; then each arm's area and sdi, mean of seeds")
    for i, k in enumerate(keys):
        print(" ".join(k), lead[i], o[i, 3].round(1), o[i, 2].round(), " | ".join(f"{np.mean([read(runs[a, s], READ)[i, 3] for s in SEEDS]):.1f} {np.mean([read(runs[a, s], READ)[i, 2] for s in SEEDS]):.0f}" for a in arms))


if __name__ == "__main__":
    os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
    if sys.argv[1] == "grow":
        grow(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1, *sys.argv[4:])
    else:
        tell(sys.argv[2])
