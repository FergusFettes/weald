"""Grow the Lake District fifths before the trees. Building, wold db83385."""

from dataclasses import replace

import numpy as np


def streams(ways, squares):
    """pan_nation.streams south of 550 km N. No northern ditch sample needed."""
    if np.any(1230 - squares[0] > 550):
        raise ValueError("northern low ground needs separate ditch distances")
    distance = np.where(ways["upland"][squares], ways["far"][squares], ways["lines"][squares])
    if not np.all(np.isfinite(distance) & (distance > 0)):
        raise ValueError("missing distance to stream")
    return distance


def settings(profile):
    from wold.settings import PROFILES

    if profile == "sun_only":
        return replace(PROFILES["release"], evaporation="sun")
    return PROFILES[profile]


def grow(data, probe, fields, profile):
    """Hold today's peat fixed for the tree years. No fen or sea history."""
    from wold.history import nation, peat
    from wold.history.grown import Grown
    from wold.history.guard import LAID
    from wold.sources.ground import DRIFT_UNITS, flows

    rules = settings(profile)
    if rules.peat_rules != "standard" or rules.perched is not None:
        raise ValueError("expected standard peat without a perched layer")
    sun = rules.evaporation == "sun"
    with np.load(data / "out/ways-29e2a945.npz") as ways:
        distance = streams(ways, probe.squares)
    way, drain, slope = (fields[k][probe.at].astype(float) for k in ("part_to_hollow", "part_drain", "part_slope"))
    present = np.isfinite(way) & np.isfinite(drain)
    if not np.all(np.isfinite(slope[present]) & (way[present] > 0)):
        raise ValueError("bad drainage on a terrain part")
    cell, part = np.where(present)
    with np.load(data / "out/in.npz") as z:
        index = {tuple(rc): i for i, rc in enumerate(z["at"])}
        s = np.array([index[rc] for rc in zip(*probe.squares, strict=True)])
        ground, _ = nation.take(z, s)
        p, past = nation.take(z, s[cell])
        spare = (z["k_pr"][s] - z["k_sun" if sun else "k_pet"][s]).sum(1) / 365.25 / 1000

    # wold peat_ground.tight, with the undug distance for rock drainage.
    rock, drift = (np.nan_to_num(fields[k][probe.at], nan=0).astype(int) for k in ("rock_unit", "drift_unit"))
    drift[np.isin(drift, [DRIFT_UNITS.index(k) for k in LAID])] = 0
    own, below, down = flows(rock, drift)
    fall = slope[present] / (2 * distance[cell])
    tight = own[cell] * fall + np.minimum(below[cell] * fall, down[cell]) < spare[cell]
    # Local flow to a hollow uses its own length and effective slope (wold bog_set).
    tan = way * drain
    p = replace(p, to_channel=way[present], slope=tan[present, None], tight=tight[:, None])

    def weather(age):
        k = past(age)
        return k | {"pet": k["pet"][int(sun)]}

    depths, lost = peat.bogs(p, weather, double_slope=rules.double_slope, **nation.month(20))
    if not np.isfinite(depths).all() or not lost < 1e-6:
        raise ValueError(f"peat growth failed, water residual {lost}")
    bog = np.zeros_like(way)
    bog[cell, part] = depths[-1, 0]
    print(profile, "tight parts", tight.sum(), "bog parts", (bog >= peat.BOG_M).sum(), "water residual", lost, flush=True)
    # Empty parts get no area of bog. MapGround still indexes part zero on dry squares.
    return Grown(0, np.array([0]), bog[None], np.zeros((1, len(s))), ground,
                 way=np.where(present, way, distance[:, None]), tan=np.where(present, tan, 0),
                 evaporation=rules.evaporation, label="building, Lake District bog alone")
