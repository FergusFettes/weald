"""Synthetic Mar Lodge weather and ground shared by the two building benches."""

import numpy as np

from weald.ground.synthetic import SyntheticGround


def monthly(glen, depth):
    if glen not in ("lui", "derry"):
        raise ValueError(glen)
    if depth is not None:
        depth = np.broadcast_to(depth, (12,))
        if glen != "derry" or not (np.isfinite(depth) & (depth >= 0)).all():
            raise ValueError(
                "depth requires Derry and finite monthly values, none above ground"
            )
    return depth


def ground(glen, side, cell, *, depth, gusts, reference, edits=None):
    """Select one class and repeat monthly depths in metres below ground."""
    depth = monthly(glen, depth)
    wet = glen == "derry"
    site = (
        dict(t_mean=5.5, t_amp=6.5, precip=1100.0, wetness=1.0)
        if wet
        else dict(t_mean=6.0, t_amp=6.5, precip=1000.0)
    )
    cls = 2 if wet else 1
    g = SyntheticGround.sites([site] * side, patches=side, cell_m=cell)

    def forcing(years):
        f = dict(g.forcing(years))
        yy = np.asarray(list(years))
        for k, v in list(f.items()):
            if np.ndim(v) >= 4 and np.shape(v)[3] == len(g.classes):
                f[k] = np.ascontiguousarray(np.asarray(v)[:, :, :, [cls]])
        sh = np.shape(f["t_cold"])
        f["site_fraction"] = np.ones(sh + (1,))
        f |= {
            "gust": np.broadcast_to(
                gusts[yy % len(gusts)][:, None, None, None], sh + (1,)
            ).copy(),
            "gust_50": np.full(sh + (1,), reference),
            "dams": np.full(sh, 16.0),
            "gyc_share": np.full(sh, 0.8),
        }
        if depth is not None:
            f["water_depth"] = np.broadcast_to(depth, sh + (1, 12)).copy()
        if edits:
            edits(f, yy, sh)
        return f

    return type(
        "G",
        (),
        {
            "pet_form": g.pet_form,
            "grid": g.grid,
            "classes": (g.classes[cls],),
            "static": g.static,
            "forcing": staticmethod(forcing),
            "accept": staticmethod(lambda *a: None),
        },
    )()
