"""What one block of Arran's 100 m cells asks of a card's memory, by places a stand: XLA's own count of the yearly step's buffers (compiled here for the processor, so a card's will differ somewhat), and the bytes of the whole state beside it.
  arran_fine_card.py PEAT W S E N [WIDTH ...]      run from a folder whose out/ holds wold's cut of the past climate, as arran_fine_peat.py
"""
import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import arran_fine_peat as A


def main(peat, box, widths):
    import jax

    from weald.run.runner import SLOT_FIELDS, _resize_slots

    seen = {}
    a = argparse.Namespace(out=tempfile.mkdtemp(), peat=peat, box=box, start=9300, years=300, period=5, water_steps=4, seed=1, block=200, bucket=128, sow=256, slots=widths[0], fit=False, pool=None, seed_years=0.0, state="sync", dtype="float32")
    nat, mg, _, name = A.build(a)
    r = nat.bl[0].runner
    step = jax.jit(r._scan_compact_impl)

    def watched(*given):
        seen["args"] = given
        return step(*given)

    r._scan_c[(False, True)] = watched  # Runner._chunk's own key for one member on its own parameters
    nat.run(range(5), 5)
    if not seen:
        raise SystemExit("the compact step was not met")
    st, *rest = seen["args"]
    given = ({**nat.bl[0].state, "_full": st["_full"]}, r.forcing(range(5, 6)), np.arange(5, 6), *rest[2:4], r.gcell)  # as Runner._chunk steps the one year in which habitats move
    stands, classes, cells = st["n"].shape[0], len(mg.classes), mg.grid.ny * mg.grid.nx
    print(f"{name}; block of {mg.grid.nx} x {mg.grid.ny} cells, {classes} habitats, {stands} stands stepped")
    for m in widths:
        s = _resize_slots(st, m)
        place = sum(np.dtype(v.dtype).itemsize for k, v in s.items() if k in SLOT_FIELDS)
        got = jax.jit(r._scan_compact_impl).lower(s, *rest).compile().memory_analysis()
        every = jax.jit(r._scan_impl).lower(_resize_slots({k: np.asarray(v) for k, v in given[0].items()}, m), *given[1:]).compile().memory_analysis()
        held = got.temp_size_in_bytes + got.argument_size_in_bytes + got.output_size_in_bytes
        whole = cells * classes * m * place
        print(f"{m} places: the step {held / 1e9:.2f} GB ({held / (stands * m):.0f} bytes a stand-place), the whole state {whole / 1e9:.2f} GB ({place} bytes a place, {stands / (cells * classes):.0%} of it stands)", flush=True)
        held = every.temp_size_in_bytes + every.argument_size_in_bytes + every.output_size_in_bytes
        print(f"    a year in which habitats move, every habitat of every cell stepped: {held / 1e9:.2f} GB ({held / (cells * classes * m):.0f} bytes a place)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], tuple(int(v) for v in sys.argv[2:6]), [int(v) for v in sys.argv[6:]] or [768, 1536, 3072])
