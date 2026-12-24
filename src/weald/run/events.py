"""Events for a national map: a taxon's first appearance in each 100 km square, and its loss, from century frames."""

from __future__ import annotations

import numpy as np

LETTERS = "ABCDEFGHJKLMNOPQRSTUVWXYZ"  # no I


def bng_square(e: float, n: float) -> str | None:
    """Ordnance Survey 100 km square letters (e.g. 'SU') for a British National Grid point, None outside the grid."""
    e100, n100 = int(e // 100_000), int(n // 100_000)
    if not (0 <= e100 < 7 and 0 <= n100 < 13):
        return None
    l1 = (19 - n100) - (19 - n100) % 5 + (e100 + 10) // 5
    l2 = (19 - n100) * 5 % 25 + e100 % 5
    return LETTERS[l1] + LETTERS[l2]


def square_events(frames, taxa, west, north, cell_m=1000.0, cover=0.05, least_km2=25.0, square_m=100_000.0):
    """frames: [(bp, ca (NY, NX, T) crown share of each cell)] or [(bp, ca, land (NY, NX))], oldest first. A taxon holds a
    square when at least least_km2 of its cells have crown over cover; an event when it first holds it, and each time it
    loses or regains it. A loss is placed on the cells that lost the taxon, those still land when land is given."""
    NY, NX = frames[0][1].shape[:2]
    e = west + (np.arange(NX) + 0.5) * cell_m
    n = north - (np.arange(NY) + 0.5) * cell_m
    sx = (np.floor(e / square_m) - np.floor(e.min() / square_m)).astype(int)  # national grid squares
    sy = (np.floor(n.max() / square_m) - np.floor(n / square_m)).astype(int)
    held = np.zeros((sy.max() + 1, sx.max() + 1, len(taxa)), bool)
    seen = held.copy()
    rows = []
    least = least_km2 * 1e6 / cell_m**2
    was = None
    for fr in frames:
        bp, ca = fr[0], fr[1]
        land = fr[2] if len(fr) > 2 else None
        on = ca > cover  # (NY, NX, T)
        cnt = np.zeros(held.shape)
        np.add.at(cnt, (sy[:, None], sx[None, :]), on.astype(float))
        now = cnt >= least
        for j, i, t in zip(*np.nonzero(now != held)):
            rr, cc = np.nonzero(sy == j)[0], np.nonzero(sx == i)[0]
            if now[j, i, t]:
                ys, xs = np.nonzero(on[np.ix_(rr, cc)][..., t])
            else:
                lost = was[np.ix_(rr, cc)][..., t] & ~on[np.ix_(rr, cc)][..., t]
                if land is not None and (lost & land[np.ix_(rr, cc)]).any():
                    lost &= land[np.ix_(rr, cc)]
                ys, xs = np.nonzero(lost) if lost.any() else np.nonzero(was[np.ix_(rr, cc)][..., t])
            ex, nx_ = e[cc][xs], n[rr][ys]
            k = int(np.argmin((ex - ex.mean()) ** 2 + (nx_ - nx_.mean()) ** 2))  # a cell that changed, near their middle
            ce, cn = float(ex[k]), float(nx_[k])
            name = bng_square(ce, cn) or f"{int(ce // 1000)} km E, {int(cn // 1000)} km N"
            km2 = round(float(cnt[j, i, t] * cell_m**2 / 1e6))
            if now[j, i, t]:
                kind = "Tree returns" if seen[j, i, t] else "Tree arrives"
                verb = "returns to" if seen[j, i, t] else "first holds"
                seen[j, i, t] = True
                rows.append(dict(bp=int(bp), east=float(ce), north=float(cn), kind=kind, km2=km2,
                                 text=f"{taxa[t].capitalize()} {verb} {name}: {km2} km² over {cover:.0%} crown"))
            else:
                rows.append(dict(bp=int(bp), east=float(ce), north=float(cn), kind="Tree gone",
                                 text=f"{taxa[t].capitalize()} gone from {name}"))
        held, was = now, on
    return rows
