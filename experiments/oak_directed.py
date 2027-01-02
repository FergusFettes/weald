"""Building #9. Directed bird caching (bird_target: uniform | light | open) on open edges and gap woods.

uv run python experiments/oak_directed.py WOOD ARM [YEARS] [--seeds 1 2 3]

Woods:
  edge         2 source columns beside 6 bare columns, 250 m cells, wrapped_y, support_m=4000
  lakes        8x8 wrapped 250 m landscape (2 km x 2 km), Lakes weather, support_m=1500
  nobeech      same as lakes without beech

All arms run on boxes@1cf1b502 (current oak middle count 0.0046), lowland seedlings, no bog,
FFT dispersal, 1536 slots, CSV on stdout compatible with experiments/oak_reduce.py.
"""
import argparse
import csv
import sys

import numpy as np
import oak_edge as edge_mod
import oak_first as bench

from weald.core.model import RAW
from weald.run.boxes import BOXES

PRESET = "1cf1b502"  # boxes before birch's measured leaf (oak middle 0.0046, leaf_stem="off")
TARGETS = ("uniform", "light", "open")


def parse_arm(wood, arm):
    """Map an arm name to weald Config overrides for the given wood."""
    target = "uniform"
    base = arm
    for t in ("light", "open"):
        if base.endswith(f"_{t}"):
            target = t
            base = base.removesuffix(f"_{t}")
            break
    changes = dict(young_end="middle", disperse_method="fft")
    if wood == "edge":
        changes.update(edges="wrapped_y", support_m=4000.0)
        if base == "off":
            if target != "uniform":
                raise ValueError("edge off cannot set bird_target")
            changes.update(bird_carry="off", rook_oak=False, jay_beech=False)
        else:
            both = base.startswith("both_")
            rest = base.removeprefix("both_")
            local = rest.startswith("local_")
            carry = rest.removeprefix("local_")
            if carry not in ("low", "high"):
                raise ValueError(f"unknown edge arm {arm!r}")
            changes.update(
                bird_carry=carry,
                bird_target=target,
                jay_beech=not local,
                rook_oak=both,
            )
        return changes

    # lakes or nobeech on 250 m 8x8 wrapped grid (2 km x 2 km)
    changes.update(edges="wrapped", support_m=1500.0)
    if base.startswith("gales_"):
        rest = base.removeprefix("gales_")
        changes.update(disturbance="storm", storm_rule="gales")
    elif base.startswith("gaps_"):
        rest = base.removeprefix("gaps_")
        changes.update(disturbance="storm+reset", storm_rule="gales", reset_besides_wind=100.0, reset_spares_below=5.0)
    else:
        raise ValueError(f"unknown wood arm {arm!r}")
    if rest == "off":
        if target != "uniform":
            raise ValueError(f"{arm!r}: off cannot set bird_target")
        changes.update(bird_carry="off", rook_oak=False, jay_beech=False)
    else:
        local = rest.startswith("local_")
        carry = rest.removeprefix("local_")
        if carry not in ("low", "high"):
            raise ValueError(f"unknown wood arm {arm!r}")
        changes.update(
            bird_carry=carry,
            bird_target=target,
            jay_beech=not local,
            rook_oak=False,
        )
    return changes


def setup(wood, arm, seed=1):
    bench.OLD_OAK = False
    bench.OLD_LEAF = True
    bench.CELL = 250.0
    bench.SLOTS = BOXES["slots"]
    changes = parse_arm(wood, arm)
    bench.ARMS[arm] = changes
    edge = wood == "edge"
    site = "lakes" if edge else wood
    return bench.make(site, arm, seed), PRESET, site, edge


def run(wood, arm, years=600, seeds=(1, 2, 3)):
    if years <= 0 or years % 50:
        raise ValueError("years must be a positive multiple of 50")
    r, label, site, edge = setup(wood, arm, seeds[0])
    names = list(r.lib.names)
    oak = names.index("oak")
    ash = names.index("ash")
    out = csv.writer(sys.stdout)
    out.writerow(["hash", "wood", "arm", "seed", "year", "column", "stems", "ba", "felled",
                  "oak_stems", "oak_recruits", "ash_recruits", "oak_seed", *names])
    for seed in seeds:
        if seed != seeds[0]:
            r.ground = bench.make(site, arm, seed).ground
        state = edge_mod.edge_start(r, seed) if edge else bench.sow(r, site, seed)
        for year in range(50, years + 1, 50):
            state, raw, area = r.run(range(year - 50, year), seed=seed, state=state)
            raw = np.asarray(raw)
            if r.slot_cap_hit or not np.isfinite(raw).all():
                raise RuntimeError((wood, arm, seed, year))
            for col in (range(2, 8) if edge else [0]):
                cut = slice(col, col + 1) if edge else slice(None)
                ha = np.asarray(area)[:, :, cut].reshape(50, -1).sum(1) / 1e4
                data = raw[:, :, cut].sum((1, 2, 3)) / ha[:, None, None]
                ba = data[-1, :, RAW.index("ba")]
                stems = data[-1, :, RAW.index("stems")]
                recruits = data[:, :, RAW.index("recruits")].sum(0)
                out.writerow([label, wood, arm, seed, year, col, stems.sum(), ba.sum(),
                              data[:, :, RAW.index("felled")].sum(), stems[oak], recruits[oak],
                              recruits[ash], data[:, oak, RAW.index("e_seed")].sum(),
                              *(100 * ba / ba.sum() if ba.sum() else np.zeros_like(ba))])
            sys.stdout.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wood", choices=["edge", "lakes", "nobeech"])
    parser.add_argument("arm")
    parser.add_argument("years", nargs="?", type=int, default=600)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    args = parser.parse_args()
    run(args.wood, args.arm, args.years, tuple(args.seeds))
