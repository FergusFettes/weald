"""Years from 1.3 m to 2 m (and on to 3 m) on Rannoch's open ground: its own air and soil (wights' rannoch-1 arena fields, 250 m
cells), no deer, no fence, no entry, no wind; birch, pine and rowan set down at 1.3 m, sparse (20 a ha), on the dry cells
in the warmer half (wights' open_hill 'low'). Two sets of rules: "arena" (what grows wights' trees: forclim-like, bins) and
"candidate" (single trees). Below 1.3 m weald grows nothing: wights counts seed to 1.3 m as browse.SEEDLING_YEARS.
args: rules seed   -> one json line"""
import json, os, sys
from pathlib import Path
import numpy as np
from weald.ground.contract import Grid, SiteClass
from weald.processes import rates

rules, seed = sys.argv[1], int(sys.argv[2])
KINDS, YEARS = ("birch", "pine", "rowan") if rules == "arena" else ("birch", "pine"), int(os.environ.get("YEARS", 30))  # the candidate's growth table has no rowan
z = np.load(Path.home() / ".cache/wights/arena/rannoch-1-ground.npz")
head = json.loads(str(z["head"]))
fields = {k[4:]: z[k] for k in z.files if k.startswith("now/")}
warm = fields["tas"].mean(-1) if fields["tas"].ndim == 3 else fields["tas"]
dry = z["dry"].astype(bool)
low = dry & (warm >= np.median(warm[dry]))


class Ground:
    yearly = False
    def __init__(self, grid, classes, fields):
        self.grid, self.classes, self.now = grid, classes, fields
    def static(self):
        return {}
    def forcing(self, years):
        return {k: np.broadcast_to(v, (len(years), *v.shape)) for k, v in self.now.items()}
    def accept(self, year, fields):
        pass


grid = Grid(*z["land"].shape, head["cell"], land=z["land"])
classes = tuple(SiteClass(**c) for c in head["classes"])
g = Ground(grid, classes, dict(fields))
g.pet_form = "runs"  # wold's evaporation, which the candidate's drought line was fitted on
from weald.taxa.library import load  # noqa: E402
if rules == "arena":
    from weald.run import recipe
    from weald.run.runner import make
    r = make(recipe.load("forclim-like"), g, dtype="float32", observe="stand", seed_rain=0.0, chunk=1, disturbance="none", est_cap=0.0,
             n_bins=10, bin_move="mean", wet_rule="limits", crowns="crowded", leaf_crown=(("hazel", 16.6),))
else:
    from weald.bench.common import runner
    cand = json.loads((Path(__file__).parent / "arms/candidate.json").read_text())["model"]
    drop = ("ground_layer", "ground_kinds", "ground_fields", "soil_food", "soil_food_lent", "disturbance", "reset_besides_wind", "climate", "drought_keep")
    kw = {k: tuple(tuple(x) if isinstance(x, list) else x for x in v) if isinstance(v, list) else v for k, v in cand.items() if k not in drop}
    for k in [k for k, v in kw.items() if isinstance(v, tuple) and v and isinstance(v[0], tuple) and isinstance(v[0][0], str)]:
        kw[k] = tuple(x for x in kw[k] if x[0] in KINDS)
    kw = {k: v for k, v in kw.items() if not (k.startswith(("crown_hazel", "young_hazel", "crown_elm")))}
    r = runner("individuals", g, lib=load("british15").subset(list(KINDS)), light_even=True, seed_rain=0.0, est_cap=0.0, disturbance="none", dtype="float32", **kw)
m, names = r.model, list(r.lib.names)
P = m.live(r.params)
st = r.init_state(0)
put = np.where(low[..., None], 1.0, 0.0) * np.asarray(st["frac"] > 0) * 20.0 * (head["cell"] ** 2 / 1e4 if rules == "arena" else 900 / 1e4)
for k in KINDS:
    st, _ = r.plant(st, k, put, 1.3, seed=seed, year=0)
tx_of = lambda: np.asarray(st["tx"]) if "tx" in st else None  # noqa: E731
first = {k: {} for k in KINDS}
mean_h = {k: [] for k in KINDS}
for y in range(YEARS):
    st, _, _ = r.run(range(y, y + 1), state=st, seed=seed)
    h, n, pe, gather = m._elements(st, P)
    h, n = np.asarray(h), np.asarray(n)
    if rules == "arena":  # bins: (..., taxa, bins); one planted cohort per kind
        for i, k in enumerate(KINDS):
            j = names.index(k)
            hk, nk = h[..., j, :], n[..., j, :]
            mean_h[k].append(round(float((hk * nk).sum() / max(nk.sum(), 1e-9)), 2))
    else:
        tx = np.asarray(st["tx"])
        for k in KINDS:
            j = names.index(k)
            sel = (tx == j) & (n > 0)
            mean_h[k].append(round(float(np.median(h[sel])) if sel.any() else -1, 2))
            for idx in zip(*np.nonzero(sel)):
                for lim in (2.0, 3.0):
                    if h[idx] >= lim and (idx, lim) not in first[k]:
                        first[k][(idx, lim)] = y + 1
def pct(k, lim):
    v = [t for (i, l), t in first[k].items() if l == lim]
    return [float(np.percentile(v, q)) for q in (10, 50, 90)] if v else None
out = {"rules": rules, "seed": seed, "cells": int(low.sum()), "mean_or_median_h": {k: mean_h[k] for k in KINDS}}
if rules != "arena":
    out["years_to"] = {k: {"2m": pct(k, 2.0), "3m": pct(k, 3.0)} for k in KINDS}
print(json.dumps(out))
