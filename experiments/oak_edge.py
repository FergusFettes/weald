"""Building #9. Run one paired comparison arm per invocation, CSV on stdout.

uv run python experiments/oak_edge.py lakes|nobeech gales|gales_edge|edge_oak|edge_others|gales_pulse|pulse_oak|pulse_others [years] [--current]
uv run python experiments/oak_edge.py edge off|low|high|both_low|both_high|local_low|local_high [years] [--current]

Defaults to the historical preset (boxes@c9e2930c: old oak and birch leaf), 600 years in woods and 100 at the edge. --current uses today's preset.
Prefix a bird arm with wind_ for gales_edge. local_* keeps beech local. Run one arm per process.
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


def split_wind(model, alternate, oak_only):
    """Building only. Evaluate both risks in the same canopy before the one storm draw."""
    base = model._gales
    oak = list(model.taxa).index("oak")

    def fall(state, *args):
        use_alternate = (state["tx"] == oak) == oak_only
        return jnp.where(use_alternate, alternate._gales(state, *args), base(state, *args))

    model._gales = fall


def setup(wood, arm, *, current=False):
    bench.OLD_OAK = not current
    bench.OLD_LEAF = not current
    pulse_split = arm in ("pulse_oak", "pulse_others")
    edge_split = arm in ("edge_oak", "edge_others")
    edge = wood == "edge"
    changes = dict(young_end="middle", disperse_method="fft")
    bench.CELL = 250.0 if edge else 30.0  # sample at quarter-km intervals over the jay reach
    if edge:
        if arm.startswith("wind_"):
            changes["storm_rule"] = "gales_edge"
        birds = arm.removeprefix("wind_")
        changes.update(edges="wrapped_y", support_m=4000.0,
                       jay_beech=not birds.startswith("local_"),
                       bird_carry=birds.removeprefix("both_").removeprefix("local_"), rook_oak=birds.startswith("both_"))
    else:
        changes["storm_rule"] = "gales_edge" if edge_split else "gales" if pulse_split else arm
    bench.SLOTS = BOXES["slots"]
    bench.ARMS[arm] = changes
    site = "lakes" if edge else wood
    r = bench.make(site, arm, 1)
    if edge_split:
        # Use the edge model as host so the tree parameters include edge_pine.
        bench.ARMS["ordinary"] = changes | dict(storm_rule="gales")
        split_wind(r.model, bench.make(site, "ordinary", 1).model, arm == "edge_others")
    if pulse_split:
        bench.ARMS["pulse"] = changes | dict(storm_rule="gales_pulse")
        split_wind(r.model, bench.make(site, "pulse", 1).model, arm == "pulse_oak")
    return r, HASH if current else "c9e2930c", site, edge


def run(wood, arm, years=None, *, current=False):
    edge = wood == "edge"
    if years is None:
        years = 100 if edge else 600
    if years <= 0 or years % 50:
        raise ValueError("years must be a positive multiple of 50")
    r, label, site, edge = setup(wood, arm, current=current)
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
                              recruits[names.index("ash")], data[:, oak, RAW.index("e_seed")].sum(),
                              *(100 * ba / ba.sum() if ba.sum() else np.zeros_like(ba))])
            sys.stdout.flush()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wood", choices=["lakes", "nobeech", "edge"])
    parser.add_argument("arm")
    parser.add_argument("years", nargs="?", type=int)
    parser.add_argument("--current", action="store_true")
    run(**vars(parser.parse_args()))
