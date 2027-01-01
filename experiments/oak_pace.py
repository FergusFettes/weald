"""Building #9, #1. Pure oak's pace beside measured stands: height, thickness and all the wood it grows, the dead put back. (oak_pace.yaml)

uv run python experiments/oak_pace.py run THICK SEED [KIND PEAK]     (THICK a hectare planted 2 m tall: 5000 | 10000; KIND oak | beech; PEAK 2.0 cm of trunk a year
    at a tree's best, Huber's, or another for the bench: young_pace.yaml; PEAK two: height on the yield
    tables' curve and trunk at White 1998's open pace, two_paces.yaml; OAK_OUT, ~/tmp/oak-pace; about a minute)
uv run python experiments/oak_pace.py table

dark_floor.py's pure oak (lowland bench, 64 stands of 30 m, no gales), 100 years, every tree followed by slot; a tree's wood counts as grown until the year before it dies.
"""
import os
import sys
import time
from pathlib import Path

import dark_floor as D
import numpy as np
import oak_first as O

OUT = Path(os.environ.get("OAK_OUT", Path.home() / "tmp/oak-pace"))
YEARS, HA = 100, O.M**2 * .09
COLS = ("age", "stems_3", "stems_7", "cm_3", "trunk", "top_m", "top_cm", "volume", "trunk_grown", "volume_grown", "h_at_18")


def name(thick, kind, peak):
    return f"{thick}" if (kind, peak) == ("oak", 2.0) else f"{kind}{peak}-{thick}"


def run(thick, seed, kind="oak", peak=2.0):
    import jax

    from weald.processes import rates
    O.gusts = D.calm
    arm = "ruler"
    if peak == "two":
        arm = "ruler_two"
        O.ARMS[arm] = O.ARMS["ruler"] | {"height_growth": "split", "open_pace": True}
    else:
        rates.KG_PEAK = (rates.KG_PEAK[0], peak)  # every tall kind, read as the model is made
    t0, r = time.time(), O.make("lowland", arm, seed)
    st = r.init_state(0)
    st, _ = r.plant(st, kind, thick * .09 * (np.asarray(st["frac"]) > 0), 2.0, seed=seed, year=0)
    live = r.model.live(r.params)

    @jax.jit
    def size(st):
        h, n, q, _ = r.model._elements(st, live)
        return h, rates.stem_dbh(h, q)
    rows, dead, was = [], np.zeros(2), None
    for y in range(YEARS + 1):
        h, d = (np.asarray(x, float).reshape(-1, O.SLOTS) for x in size(st))
        n, tx = (np.asarray(st[k]).reshape(-1, O.SLOTS) for k in ("n", "tx"))
        ba = np.pi / 4e4 * d**2 * n
        wood = np.stack([ba, rates.GB_FORM * ba * h])
        if was is not None:
            gone = was[0] & ~((n > 0) & (tx == was[1]) & (d >= was[2] - 1e-6))
            dead += was[3][:, gone].sum(1)
        was = (n > 0, tx, d, wood)
        big = n * (d >= 3)
        top = np.argsort(-np.where(n > 0, d, 0), 1)[:, :9]  # the 100 thickest a hectare, as Booklet 34's top height
        rows.append([y, big.sum() / HA, (n * (d >= 7)).sum() / HA, np.sqrt((big * d**2).sum() / max(big.sum(), 1)), ba.sum() / HA, np.take_along_axis(h, top, 1).mean(),
                     np.take_along_axis(d, top, 1).mean(), wood[1].sum() / HA, *((wood.sum((1, 2)) + dead) / HA),
                     np.average(h, weights=n * (abs(d - 18) < 2) + 1e-12)])
        if y < YEARS:
            st = r.run(range(y, y + 1), state=st, seed=seed, continuing=y > 0)[0]
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{name(thick, kind, peak)}-{seed}.npz", rows=np.array(rows))
    print(name(thick, kind, peak), seed, f"{time.time() - t0:.0f} s", flush=True)


def table():
    for which in [(5000, "oak", 2.0), *((10000, k, v) for k in ("oak", "beech") for v in (2.0, 1.0, "two"))]:
        zs = [np.load(p)["rows"] for p in sorted(OUT.glob(f"{name(*which)}-[0-9].npz"))]
        if zs:
            print(f"\n{which[1]}, {which[0]} a ha, peak {which[2]} cm a year, {len(zs)} seeds\n  " + " ".join(f"{c:>12s}" for c in COLS) + "  grown m3 a year")
            for r in np.mean(zs, 0)[[0, 10, 15, 20, 25, 30, 37, 40, 42, 45, 50, 55, 57, 60, 65, 80, 100]]:
                print("  " + " ".join(f"{v:12.1f}" for v in r) + f"  {r[9] / max(r[0], 1):.1f}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"] and len(sys.argv) in (4, 6):
        run(int(sys.argv[2]), int(sys.argv[3]), *((sys.argv[4], sys.argv[5] if sys.argv[5] == "two" else float(sys.argv[5])) if sys.argv[4:] else ()))
    elif sys.argv[1:] == ["table"]:
        table()
    else:
        sys.exit(__doc__)
