"""Building #9. Run one paired comparison arm per invocation, CSV on stdout.

uv run python experiments/oak_edge.py lakes|nobeech gales|gales_pulse|pulse_oak|pulse_others
uv run python experiments/oak_edge.py edge off|low|high|both_low|both_high
"""
import csv
import sys

import jax.numpy as jnp
import numpy as np
import oak_first as bench

from weald.core.model import RAW
from weald.run.boxes import BOXES, HASH

# Synthetic edge prior: two columns of mature sources, then six bare.
# Equal numbers of oak and competitors, three other kinds with different seed reach.
SOURCE = ["oak", "ash", "oak", "birch", "oak", "beech", "oak", "ash"]


def edge_start(r, seed):
    state = r.init_state(0)
    cells = np.full((8, 8), "", dtype="U6")
    cells[:, 0] = np.roll(SOURCE, 1)
    cells[:, 1] = SOURCE
    for kind in sorted(set(SOURCE)):
        # Prior: 20 trees per 900 m2 patch at the bench's 18 m starting height.
        state, _ = r.plant(state, kind, 20 * (cells == kind), 18.0, seed=seed)
    return state


def split_wind(model, pulse, oak_only):
    """Building only. Evaluate both risks in the same canopy before the one storm draw."""
    ordinary = model._gales
    oak = list(model.taxa).index("oak")

    def fall(state, *args):
        use_pulse = (state["tx"] == oak) == oak_only
        return jnp.where(use_pulse, pulse._gales(state, *args), ordinary(state, *args))

    model._gales = fall


def run(wood, arm, years=600):
    split = arm in ("pulse_oak", "pulse_others")
    edge = wood == "edge"
    changes = dict(young_end="middle", disperse_method="fft")
    if edge:
        bench.CELL = 250.0  # sample at quarter-km intervals over the jay reach
        changes.update(edges="wrapped_y", support_m=4000.0,
                       bird_carry=arm.removeprefix("both_"), rook_oak=arm.startswith("both_"))
    else:
        changes.update(storm_rule="gales" if split else arm)
    bench.SLOTS = BOXES["slots"]
    bench.ARMS[arm] = changes
    site = "lakes" if edge else wood
    r = bench.make(site, arm, 1)
    if split:
        bench.ARMS["pulse"] = changes | dict(storm_rule="gales_pulse")
        split_wind(r.model, bench.make(site, "pulse", 1).model, arm == "pulse_oak")
    names = list(r.lib.names)
    oak = names.index("oak")
    out = csv.writer(sys.stdout)
    out.writerow(["hash", "wood", "arm", "seed", "year", "column", "stems", "ba", "felled",
                  "oak_stems", "oak_recruits", "ash_recruits", "oak_seed", *names])
    for seed in (1, 2, 3):
        # Same grid and settings, fresh gust series. Reuse the compiled step.
        if seed != 1:
            r.ground = bench.make(site, arm, seed).ground
        state = edge_start(r, seed) if edge else bench.sow(r, site, seed)
        for year in range(50, (100 if edge else years) + 1, 50):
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
                out.writerow([HASH, wood, arm, seed, year, col, stems.sum(), ba.sum(),
                              data[:, :, RAW.index("felled")].sum(), stems[oak], recruits[oak],
                              recruits[names.index("ash")], data[:, oak, RAW.index("e_seed")].sum(),
                              *(100 * ba / ba.sum() if ba.sum() else np.zeros_like(ba))])
            sys.stdout.flush()


if __name__ == "__main__":
    run(*sys.argv[1:3], *map(int, sys.argv[3:]))
