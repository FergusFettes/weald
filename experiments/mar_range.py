"""Building #4. Run from the root with uv run python experiments/mar_range.py."""

import argparse
import csv
import sys
from itertools import product
from pathlib import Path

import numpy as np

from weald.bench.common import make, recipe, taxa
from weald.bench.mar import ground
from weald.core.model import RAW
from weald.run.boxes import REP, boxes

# mar_water's calm control and cell size. A pair of seed trees on one hectare.
SIDE, CELL = 4, 25.0
SLOTS = {"low": 512, "high": 2048}
DEPTHS = (7, 17, 35, 43)
ENDS = ("low", "high")
SEEDS = (1, 2, 3)


def wood(glen, cm, end, rule):
    if (cm is None) != (rule is None) or rule not in (None, "hard", "kind"):
        raise ValueError("Name hard or kind with depth, neither for class alone")
    depth = None if cm is None else cm / 100

    def soil(f, yy, sh):
        if glen == "derry":
            # Prior for bog peat from highland_peat, held across Derry controls.
            f["base_status"] = np.full(sh + (1,), 0.1)

    g = ground(
        glen, SIDE, CELL, depth=depth, gusts=np.zeros(1), reference=30.0, edits=soil
    )
    cfg, _ = boxes(
        young_end=end,
        seedling_end="hill",
        bog="none" if depth is None else "thin",
        drought_slopes=g.pet_form,
        changes=dict(
            leaf_crown=(),
            drought_keep=(),
            patch_m2=CELL**2,
            slots=SLOTS[end],
            seedling_wet=rule,
        ),
        edges="wrapped",
        light_even=True,
        seed_rain=0.0,
        chunk=10,
        disperse_method="fft",
    )
    return make(recipe(REP), g, lib=taxa(["pine", "birch"]), **cfg)


def grow(r, seed, stop):
    st = r.init_state(0)
    # Same location and height for both, so neither starts nearer bare ground.
    want = np.zeros(st["frac"].shape)
    want[0, 0] = 1
    for kind in ("pine", "birch"):
        st, _ = r.plant(st, kind, want, 18.0, seed=seed, year=0)
    _, raw, ground_area = r.run(range(stop), state=st, seed=seed)
    np.testing.assert_allclose(ground_area.reshape(stop, -1).sum(1), 10000)
    counts = np.asarray(raw[..., RAW.index("stems")]).sum(-1)
    area = np.asarray(raw[..., RAW.index("ba")]).reshape(stop, -1, 2).sum(1)
    peak = round(counts.max())
    if (
        r.slot_cap_hit
        or peak >= r.cfg.slots
        or not np.isfinite(area).all()
        or (area.sum(1) <= 0).any()
    ):
        raise ValueError((peak, seed))
    for year in (30, stop):
        a = area[year - 1]
        shares = [100 * a[r.lib.names.index(k)] / a.sum() for k in ("pine", "birch")]
        yield year, *np.round([*shares, counts[year - 1].sum(), a.sum()], 6), peak


def cases(trial=False):
    if trial:
        depths, ends = (7,), ("low",)
    else:
        depths, ends = DEPTHS, ENDS
    for end in ends:
        if not trial:
            for glen in ("lui", "derry"):
                yield glen, None, end, None
        for cm, rule in product(depths, ("hard", "kind")):
            yield "derry", cm, end, rule


def report(path):
    """Each difference is kind minus hard for the same seed, in seed order."""
    results = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            key = (
                row["glen"],
                int(row["cm"]) if row["cm"] else None,
                row["end"],
                row["rule"] if row["rule"] != "class" else None,
                int(row["seed"]),
                int(row["year"]),
            )
            values = np.array(
                [float(row[k]) for k in ("pine", "birch", "stems", "area", "peak")]
            )
            if (
                key in results
                or not np.isfinite(values).all()
                or values[-1] >= SLOTS[row["end"]]
            ):
                raise ValueError(row)
            np.testing.assert_allclose(values[:2].sum(), 100, atol=2e-6, rtol=0)
            results[key] = np.append(values, values[0] * values[3] / 100)
    expected = {(*case, s, y) for case, s, y in product(cases(), SEEDS, (30, 100))}
    if results.keys() != expected:
        raise ValueError(results.keys() ^ expected)
    print("year end cm: pine points, birch points, stems/ha, area m2/ha, pine m2/ha")
    for year, end, cm in product((30, 100), ENDS, DEPTHS):
        hard, kind = (
            np.stack([results["derry", cm, end, rule, s, year] for s in SEEDS])
            for rule in ("hard", "kind")
        )
        if cm == 43:
            np.testing.assert_array_equal(kind, hard)
        print(year, end, cm, (kind - hard)[:, [0, 1, 2, 3, 5]].T.round(3).tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("trial", "run", "report"), default="run", nargs="?"
    )
    parser.add_argument("--entry", choices=ENDS)
    args = parser.parse_args()
    if args.entry and args.mode != "run":
        parser.error("--entry only applies to a full run")
    if args.mode == "report":
        report(Path(__file__).with_suffix(".csv"))
    else:
        trial = args.mode == "trial"
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(
            "glen,cm,end,rule,seed,year,pine,birch,stems,area,peak".split(",")
        )
        for glen, cm, end, rule in cases(trial):
            if args.entry and end != args.entry:
                continue
            r = wood(glen, cm, end, rule)
            for seed in (1,) if trial else SEEDS:
                for row in grow(r, seed, 50 if trial else 100):
                    writer.writerow([glen, cm, end, rule or "class", seed, *row])
                sys.stdout.flush()
