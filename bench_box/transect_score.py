"""Score a transect run against the finished joined run on the same window: crown shares (mean absolute error over taxa and
centuries, points) and arrival along the line (first century a taxon passes 1 % crown cover in each 50 km band, mean
absolute difference in years over taxon-bands that arrive in either; one that never arrives counts as arriving at 0 BP).

Mix distance: half the summed absolute difference in shares (the share of the mix in the wrong tree, %), over the whole
line, in the worst 50 km band, and the worst taxon's own share difference, each as a mean over centuries.

A band with trees in one run and none in the other is a full miss (100). Each run is scored with the joined run's bog squares
in and out.

uv run python bench_box/transect_score.py <joined run frames> <transect frames> [...] [--on <narrower transect>]"""
import json
import sys
from pathlib import Path

import numpy as np

BAND, FIRST = 50, 0.01


def frames(d):
    return {int(p.stem.split("_")[1]): p for p in Path(d).glob("frame_*.npz")}


def load(d, window=None):
    m = np.load(Path(d) / "meta.npz")
    out = {}
    for bp, p in frames(d).items():
        ca = np.load(p)["ca"].astype("f4")
        out[bp] = ca if window is None else ca[window]
    return m, out


def bog_squares(F, taxa, frac=0.9, after=8500):
    """Squares the joined run gives to alder (at least frac of the crowns in at least half the frames after `after` BP):
    its grown bog, where wold handed peat over as rock."""
    a = list(taxa).index("alder")
    late = [b for b in F if b <= after]
    hits = sum((F[b][..., a] >= frac * F[b].sum(-1)) & (F[b].sum(-1) > 0) for b in late)
    return hits >= 0.5 * len(late)


def score(full, tx, drop_bog=False, on=None):
    """on: another transect's folder, to score this one cut to that one's window."""
    fm = np.load(Path(full) / "meta.npz")
    tm = np.load(Path(tx) / "meta.npz")
    cut = None
    if on is not None:
        om = np.load(Path(on) / "meta.npz")
        cy, cx = int((tm["north"] - om["north"]) // 1000), int((om["west"] - tm["west"]) // 1000)
        cut = (slice(cy, cy + om["land"].shape[0]), slice(cx, cx + om["land"].shape[1]))
        tm = om
    y0, x0 = int((fm["north"] - tm["north"]) // 1000), int((tm["west"] - fm["west"]) // 1000)
    land = tm["land"].copy()
    win = (slice(y0, y0 + land.shape[0]), slice(x0, x0 + land.shape[1]))
    _, F = load(full, win)
    _, X = load(tx, cut)
    bps = sorted(set(F) & set(X), reverse=True)
    if drop_bog:
        land &= ~bog_squares(F, tm["taxa"])
    share = lambda ca: ca[land].sum(0) / max(ca[land].sum(), 1e-9)  # noqa: E731
    smae = float(np.mean([np.abs(share(F[b]) - share(X[b])).mean() for b in bps]) * 100)
    along = 0 if land.shape[0] > land.shape[1] else 1  # bands along the long axis
    edges = range(0, land.shape[along], BAND)
    band = lambda e: (slice(e, e + BAND), slice(None)) if along == 0 else (slice(None), slice(e, e + BAND))  # noqa: E731
    def mix(a, b):  # trees on one side only is a full miss
        if (a.sum() > 0) != (b.sum() > 0):
            return 100.0
        return 0.5 * np.abs(a - b).sum() * 100
    line = float(np.mean([mix(share(F[b]), share(X[b])) for b in bps if F[b][land].sum() > 0 or X[b][land].sum() > 0]))
    worst_taxon = np.mean([np.abs(share(F[b]) - share(X[b])) for b in bps], 0) * 100
    by_band = []
    for e in edges:
        lb = land[band(e)]
        if lb.sum() < 100:
            continue
        bs = lambda ca: ca[band(e)][lb].sum(0) / max(ca[band(e)][lb].sum(), 1e-9)  # noqa: E731
        by_band.append(float(np.mean([mix(bs(F[b]), bs(X[b])) for b in bps if F[b][band(e)][lb].sum() > 0 or X[b][band(e)][lb].sum() > 0])))
    diffs = []
    for e in edges:
        sl = (slice(e, e + BAND), slice(None)) if along == 0 else (slice(None), slice(e, e + BAND))
        lb = land[sl]
        if lb.sum() < 100:
            continue
        for t in range(len(tm["taxa"])):
            arr = []
            for S in (F, X):
                hit = [b for b in bps if S[b][sl][..., t][lb].sum() > FIRST * lb.sum()]
                arr.append(hit[0] if hit else 0)
            if arr[0] or arr[1]:
                diffs.append(abs(arr[0] - arr[1]))
    wt = int(np.argmax(worst_taxon))
    return dict(mix_line_pct=round(line, 1), mix_worst_band_pct=round(max(by_band), 1), mix_band_mean_pct=round(float(np.mean(by_band)), 1),
                worst_taxon=str(tm["taxa"][wt]), worst_taxon_pts=round(float(worst_taxon[wt]), 1), share_mae_pts=round(smae, 2), arrival_mae_yr=round(float(np.mean(diffs)), 0), bands_taxa=len(diffs),
                land_km2=int(land.sum()), centuries=len(bps))


if __name__ == "__main__":
    args = sys.argv[2:]
    on = None
    if "--on" in args:
        i = args.index("--on")
        on, args = args[i + 1], args[:i] + args[i + 2:]
    for d in args:
        for nb in (False, True):
            print(json.dumps({"run": Path(d).name, "on": Path(on).name if on else None, "bog": "out" if nb else "in"} | score(sys.argv[1], d, nb, on)), flush=True)
