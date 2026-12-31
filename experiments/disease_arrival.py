"""Building #113. Isolate disease in a planted strip. Distances in km, one patch per km."""
import sys

import numpy as np

from weald.bench.common import runner, taxa
from weald.core.model import RAW
from weald.ground.synthetic import SyntheticGround
from weald.processes.rates import DISEASE_REACH, DISEASES


def strip(size, band):
    ground = SyntheticGround.sites([{}] * size, cell_m=1000.)
    arrival = (50, ((0, 0),), band) if band else None
    return runner("individuals", ground, lib=taxa(["elm", "ash", "oak"]), patch_m2=240., slots=64,
                  est_cap=0., seed_rain=0., disturbance_interval=None, dispersal="none", disease="high",
                  mortality=DISEASES, disease_arrival=arrival, observe="stand", chunk=10)


def wood(r, seed):
    st = r.init_state()
    for kind in r.lib.names:
        st, added = r.plant(st, kind, 8 * (np.asarray(st["frac"]) > 0), 12., dbh=16., seed=seed)
        assert added.sum() == 8 * r.grid.shape[0]
    return st


def run(r, seed):
    st = wood(r, seed)
    crossing = {}
    for start, end in [(0, 50), *((i, i+1) for i in range(50, 130))]:
        st, raw, area = r.run(range(start, end), state=st, seed=seed)
        assert not r.slot_cap_hit and np.isfinite(raw).all()
        for name in DISEASES:
            if name in st and name not in crossing and st[name][-1, 0]:
                crossing[name] = start - 50
        if end in (50, 60, 100, 130):
            # Last fifth of the strip. Stems and trunk area per ha, crown area per ha and shares.
            block = slice(4 * r.grid.shape[0] // 5, None)
            total = raw[-1, block].sum((0, 1, 2)) * 10000 / area[-1, block].sum()
            ca = total[:, RAW.index("ca")]
            yield np.r_[total[:, RAW.index("stems")].sum(), total[:, RAW.index("ba")].sum(), ca, 100*ca/ca.sum()]
    print(seed, "years to last cell", crossing, flush=True)


def main(size):
    base = {}
    for band in (None, *DISEASE_REACH):
        r = strip(size, band)
        print(band, r.lib.names, flush=True)
        for seed in (1, 2, 3):
            result = np.array(list(run(r, seed)))
            if not band:
                base[seed] = result
            print(np.round(result if not band else result - base[seed], 2), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
