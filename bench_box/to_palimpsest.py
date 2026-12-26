"""weald national frames as a palimpsest history: leading tree, tree cover, crown_<Tree> in m2 a ha, first arrivals and losses.
uv run --project $PALIMPSEST_DIR --with "zarr>=3" python -I bench_box/to_palimpsest.py FRAMES_DIR RUN50.zarr STORE.zarr OUT.npz TITLE FAULTS"""
import os, sys
from pathlib import Path

import numpy as np
import zarr

sys.path.insert(0, os.path.join(os.environ["PALIMPSEST_DIR"], "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from weald.run.events import square_events  # noqa: E402
from from_landsim import KM, NORTH, WEST, height  # noqa: E402

from palimpsest.history import History, Writer, add_events, arrivals  # noqa: E402
from palimpsest.models.trees import COLOURS  # noqa: E402


TAXA = ["birch", "pine", "hazel", "oak", "elm", "alder", "lime", "ash", "beech", "willow", "juniper", "aspen", "yew", "holly"]
STEP = 100.0  # m2 a ha per unit; layered crowns pass 12,750

frames_dir, run50, store, out, title, faults = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4]), sys.argv[5], sys.argv[6]
files = sorted(frames_dir.glob("frame_*.npz"), reverse=True)  # oldest first
bps = [int(np.load(f)["bp"]) for f in files]
meta = frames_dir / "meta.npz"
if run50 == "-" and meta.exists():  # a run on wold's ground: today's coast throughout, its own grid
    mt = np.load(meta)
    land = np.broadcast_to(mt["land"], (len(bps),) + mt["land"].shape)
    WEST, NORTH, TAXA = float(mt["west"]), float(mt["north"]), [str(t) for t in mt["taxa"]]
    elevation = None
else:
    w50 = zarr.open_group(run50, mode="r")
    wbp = list(np.asarray(w50.attrs["years_bp"]).astype(int))
    wt = np.asarray(w50["wetland_type"][:])
    land = np.stack([wt[min(range(len(wbp)), key=lambda i: abs(wbp[i] - bp))] != 255 for bp in bps])
    elevation = height(Path(store))
credit = f"weald national ({frames_dir.name}), blocks of 260 x 220 km"


class Frames:
    """Crown share of each cell (y, x, T), one frame at a time, oldest first."""

    def __getitem__(self, i):
        f = np.load(files[i])
        return bps[i], f["ca"].astype("f4") * land[i][..., None], land[i] > 0

    def __len__(self):
        return len(files)

    def __iter__(self):
        return (self[i] for i in range(len(files)))


with Writer(out, years_bp=bps, land=land, west=WEST, north=NORTH, cell_m=KM, elevation=elevation, title=title, credit=credit, faults=faults) as w:
    cell = w.cell
    nt = len(bps)
    lead, cover = np.zeros((nt, len(cell)), "u1"), np.zeros((nt, len(cell)), "u1")
    crowns = np.zeros((len(TAXA), nt, len(cell)), "u1")
    for i, (_, ca, _) in enumerate(Frames()):  # one century at a time, in single bytes
        c = ca.reshape(-1, len(TAXA))[cell] * 1e4  # m2 a ha
        total = c.sum(-1)
        lead[i] = np.where(total < 1000, 0, c.argmax(-1) + 1)
        cover[i] = np.minimum(total / 100, 100).round()
        crowns[:, i] = np.minimum(c / STEP, 255).round().T
    w.layer(lead, key="lead", label="Leading tree", group="Forest", labels=["Few trees", *(t.capitalize() for t in TAXA)],
            colours=["#e8e5dd", *(COLOURS.get(t, "#777777") for t in TAXA)], text="The tree with most crown, where crowns cover a tenth of the ground or more.")
    w.layer(cover, key="cover", label="Tree cover", group="Forest", lo=0, step=1, unit="%", max=100, ramp="green")
    for k, t in enumerate(TAXA):
        w.layer(crowns[k], key=f"crown_{t}", label=t.capitalize(), group="Trees", lo=0, step=STEP, unit="m²/ha", max=25500, ramp="green",
                text="Crown area a hectare of ground.")
rows = arrivals(History(out), 500, 25, "crown_")
gone = [e for e in square_events(Frames(), TAXA, WEST, NORTH, cell_m=KM) if e["kind"] != "Tree arrives"]
add_events(out, rows + gone)
print(len(cell), "cells,", len(rows), "arrivals,", len(gone), "losses and returns")
