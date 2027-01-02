"""Building #9. Replace the pulse wood's acorns with the paired ordinary crop."""
import csv
import sys
from pathlib import Path

import numpy as np
import oak_first as bench

from weald.core.model import RAW
from weald.run.boxes import BOXES

PRESET = "c9e2930c"  # historical oak and birch leaf (oak_replay.yaml)


def setup(wood, arm):
    bench.OLD_OAK = True
    bench.OLD_LEAF = True
    bench.CELL = 30.0
    bench.SLOTS = BOXES["slots"]
    rule = "gales_pulse" if arm == "replay" else arm
    bench.ARMS[arm] = dict(young_end="middle", disperse_method="fft", storm_rule=rule)
    r = bench.make(wood, arm, 1)
    oak = list(r.lib.names).index("oak")
    if arm == "replay":
        # Replace only oak. The bench has no background rain or rook dispersal.
        local = r.model.seed_density

        def without_oak(*args, **kwargs):
            return local(*args, **kwargs).at[..., oak].set(0)

        r.model.seed_density = without_oak
    return r, PRESET


def run(wood, arm, folder, years=600):
    r, label = setup(wood, arm)
    names = list(r.lib.names)
    oak = names.index("oak")

    out = csv.writer(sys.stdout)
    out.writerow(["hash", "wood", "arm", "seed", "year", "column", "stems", "ba", "felled",
                  "oak_stems", "oak_recruits", "ash_recruits", "oak_seed", *names])
    for seed in (1, 2, 3):
        r.ground = bench.make(wood, arm, seed).ground
        path = folder / f"{label}-{wood}-{seed}.npy"
        if arm == "replay":
            crop = np.load(path)

            def forcing(span, read=r.ground.forcing, crop=crop):
                incoming = np.zeros((*crop[span].shape, len(names)), dtype=crop.dtype)
                incoming[..., oak] = crop[span]
                return read(span) | {"seed_in": incoming}

            r.ground.forcing = forcing
        state = bench.sow(r, wood, seed)
        crops = []
        for year in range(50, years + 1, 50):
            span = range(year - 50, year)
            state, raw, area = r.run(span, seed=seed, state=state)
            raw, area = np.asarray(raw), np.asarray(area)
            if r.slot_cap_hit or not np.isfinite(raw).all():
                raise RuntimeError((wood, arm, seed, year))
            # One fully plantable class. e_seed counts landed seeds per patch.
            landed = raw[..., oak, RAW.index("e_seed")] / area
            crops.append(landed.squeeze(-1))
            if arm == "replay":
                np.testing.assert_allclose(crops[-1], crop[span], rtol=1e-6)
            ha = area.reshape(50, -1).sum(1) / 1e4
            data = raw.sum((1, 2, 3)) / ha[:, None, None]
            ba = data[-1, :, RAW.index("ba")]
            stems = data[-1, :, RAW.index("stems")]
            recruits = data[:, :, RAW.index("recruits")].sum(0)
            out.writerow([label, wood, arm, seed, year, 0, stems.sum(), ba.sum(),
                          data[:, :, RAW.index("felled")].sum(), stems[oak], recruits[oak],
                          recruits[names.index("ash")], data[:, oak, RAW.index("e_seed")].sum(),
                          *(100 * ba / ba.sum())])
            sys.stdout.flush()
        if arm == "gales":
            np.save(path, np.concatenate(crops))


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], Path(sys.argv[3]), *map(int, sys.argv[4:]))
