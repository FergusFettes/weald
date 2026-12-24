"""Score a transect run against the finished joined run on the same window: crown shares (mean absolute error over taxa and
centuries, points) and arrival along the line (first century a taxon passes 1 % crown cover in each 50 km band, mean
absolute difference in years over taxon-bands that arrive in either; one that never arrives counts as arriving at 0 BP).

Mix distance: half the summed absolute difference in shares (the share of the mix in the wrong tree, %), over the whole
line, in the worst 50 km band, and the worst taxon's own share difference, each as a mean over centuries.

uv run python bench_box/transect_score.py <joined run frames> <transect frames> [...]"""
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


def score(full, tx):
    fm = np.load(Path(full) / "meta.npz")
    tm = np.load(Path(tx) / "meta.npz")
    y0, x0 = int((fm["north"] - tm["north"]) // 1000), int((tm["west"] - fm["west"]) // 1000)
    land = tm["land"]
    win = (slice(y0, y0 + land.shape[0]), slice(x0, x0 + land.shape[1]))
    _, F = load(full, win)
    _, X = load(tx)
    bps = sorted(set(F) & set(X), reverse=True)
    share = lambda ca: ca[land].sum(0) / max(ca[land].sum(), 1e-9)  # noqa: E731
    smae = float(np.mean([np.abs(share(F[b]) - share(X[b])).mean() for b in bps]) * 100)
    along = 0 if land.shape[0] > land.shape[1] else 1  # bands along the long axis
    edges = range(0, land.shape[along], BAND)
    band = lambda e: (slice(e, e + BAND), slice(None)) if along == 0 else (slice(None), slice(e, e + BAND))  # noqa: E731
    mix = lambda a, b: 0.5 * np.abs(a - b).sum() * 100  # noqa: E731
    line = float(np.mean([mix(share(F[b]), share(X[b])) for b in bps]))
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
    for d in sys.argv[2:]:
        print(json.dumps({"run": Path(d).name} | score(sys.argv[1], d)), flush=True)
