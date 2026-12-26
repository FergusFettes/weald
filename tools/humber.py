"""First real-ground run: 10 km squares of the Humber window from wold's national natural store, mosaic against
tile habitats, three wetness versions, two seed levels and local seed after founding.

uv run --extra tiles python tools/humber.py <squares.csv> <out_dir> [--quick]
squares.csv: label, x, y (south-west corner, m, EPSG:27700).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from weald.bench.common import SEED_RAIN, runner
from weald.core.model import RAW
from weald.ground.tiles import TileGround
from weald.taxa.library import load

STORE = os.environ.get("WOLD_GB")  # wold's natural store of Britain
LOW = 0.02
VARIANTS = [(h, w, s) for h in ("mosaic", "tile") for w in ("class", "cell", "rescaled") for s in ("always", "0.02")] + [
    (h, "class", "local") for h in ("mosaic", "tile")]
SEED = {"always": dict(seed_rain=SEED_RAIN), "0.02": dict(seed_rain=LOW),
        "local": dict(seed_rain=SEED_RAIN, seed_rain_years=50, dispersal="two_dt")}
BA, STEMS = RAW.index("ba"), RAW.index("stems")


def summarise(raw, area, g, taxa, last=100):
    """raw (year, ny, nx, C, T, R), area (year, ny, nx, C)."""
    ba = raw[..., BA]
    a = area[-last:].mean(0)  # (ny, nx, C)
    b = ba[-last:].mean(0)  # (ny, nx, C, T) m2
    names = [c.name for c in g.classes]
    tree = a * (1 - np.asarray([c.treeless for c in g.classes], float))
    tot = b.sum((0, 1, 2))
    share = tot / max(tot.sum(), 1e-12)
    out = {"ba_m2ha": float(tot.sum() / tree.sum() * 1e4), "n_eff": float(np.exp(-(share[share > 0] * np.log(share[share > 0])).sum())),
           "n_taxa_1pct": int((share >= 0.01).sum())}
    out |= {f"share_{t}": float(s) for t, s in zip(taxa, share)}
    cell = b.sum(2)  # (ny, nx, T)
    cs = cell / np.maximum(cell.sum(-1, keepdims=True), 1e-12)
    ne = np.exp(-np.where(cs > 0, cs * np.log(np.where(cs > 0, cs, 1)), 0).sum(-1))
    w = tree.sum(-1) * (cell.sum(-1) > 0)
    out["n_eff_cell"] = float((ne * w).sum() / max(w.sum(), 1e-12))
    stand = b.sum(-1)
    dom = np.where(stand > 0, b.argmax(-1), -1)
    for i, t in enumerate(taxa):
        out[f"area_{t}"] = float(tree[dom == i].sum() / tree.sum())
    out["area_none"] = float(tree[dom == -1].sum() / tree.sum())
    if "riverbank" in names:
        k = names.index("riverbank")
        rb = b[..., k, :].sum((0, 1))
        out["riverbank_ba_m2ha"] = float(rb.sum() / tree[..., k].sum() * 1e4)
        out["riverbank_white_willow_share"] = float(rb[taxa.index("white_willow")] / max(rb.sum(), 1e-12))
        out["riverbank_top"] = taxa[int(rb.argmax())] if rb.sum() > 0 else "none"
    yr = ba.sum((1, 2, 3, 4)) / tree.sum() * 1e4
    n = len(yr)
    w = min(100, n // 4)
    out["ba_change_last2"] = float((yr[-w:].mean() - yr[-2 * w:-w].mean()) / max(yr[-w:].mean(), 1e-9))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("squares")
    ap.add_argument("out")
    ap.add_argument("--years", type=int, default=800)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--only", default=None, help="label of one square")
    ap.add_argument("--store", action="append", default=None, help="store root(s); default WOLD_GB")
    ap.add_argument("--fallback", action="append", default=[], help="field=value, used where the field has gaps")
    ap.add_argument("--bank-index", type=float, default=None,
                    help="what-if: the riverbank's drought index (aet_pet_tm) set to this value")
    ap.add_argument("--no-flood-hazard", action="store_true", help="what-if: the unsourced flood hazard off")
    ap.add_argument("--variants", default=None, help="comma list of habitats/wetness/seed to run")
    a = ap.parse_args()
    if not (a.store or STORE):
        ap.error("name a store: --store or WOLD_GB")
    sq = pd.read_csv(a.squares)
    if a.only:
        sq = sq[sq.label == a.only]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lib = load("british15+riparian")
    if a.no_flood_hazard:
        from weald.processes import rates
        rates.FLOOD_HAZARD = 0.0
    rows, used = [], {}
    variants = [tuple(v.split("/")) for v in a.variants.split(",")] if a.variants else VARIANTS
    for store, s in ((st, s) for st in (a.store or [STORE]) for s in sq.itertuples()):
        box = (s.x, s.y, s.x + 10000, s.y + 10000)
        for habitats, wetness, seed in variants:
            fb = {k: float(v) for k, v in (f.split("=") for f in a.fallback)}
            g = TileGround(store, box, wetness=wetness, habitats=habitats, fallbacks=fb)
            if a.bank_index is not None and "riverbank" in [c.name for c in g.classes]:
                g._year()["aet_pet_tm"][..., [c.name for c in g.classes].index("riverbank")] = a.bank_index
            used[f"{Path(store).name}/{s.label}/{habitats}/{wetness}"] = g.used
            run = runner("bins", g, lib=lib, observe="stand", **SEED[seed])
            t0 = time.time()
            for k in range(a.seeds):
                _, raw, area = run.run(range(a.years), seed=k + 1)
                r = summarise(np.asarray(raw), np.asarray(area), g, lib.names)
                rows.append({"store": Path(store).name, "res_m": g.grid.cell_m, "square": s.label, "x": s.x, "y": s.y, "habitats": habitats, "wetness": wetness,
                             "seed_supply": seed, "bank_index": a.bank_index, "flood_hazard": not a.no_flood_hazard, "member": k, "runtime_s": time.time() - t0, **r})
            print(Path(store).name, s.label, habitats, wetness, seed, f"{time.time() - t0:.0f} s", f"BA {rows[-1]['ba_m2ha']:.1f}", flush=True)
            pd.DataFrame(rows).to_csv(out / "humber.csv", index=False)
    (out / "ground_used.json").write_text(json.dumps(used, indent=1))


if __name__ == "__main__":
    main()
