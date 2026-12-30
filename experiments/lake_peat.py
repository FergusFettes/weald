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


def lowland_distance(squares, elevation, lines):
    """wold pan_nation.streams uses p_to_channel below the uplands south of 550 km N."""
    if np.any(1230 - squares[0] > 550) or not np.all(elevation <= 200):
        raise ValueError("river lines alone require southern low ground")
    if not np.all(np.isfinite(lines) & (lines > 0)):
        raise ValueError("missing distance to stream")
    return lines


def grow(data, probe, fields, profile, *, lowland=False):
    """Hold today's peat fixed for the tree years. No fen or sea history."""
    from wold.history import nation, peat
    from wold.history.grown import Grown
    from wold.history.guard import LAID
    from wold.sources.ground import DRIFT_UNITS, flows

    rules = settings(profile)
    if rules.peat_rules != "standard" or rules.perched is not None:
        raise ValueError("expected standard peat without a perched layer")
    sun = rules.evaporation == "sun"
    with np.load(data / "out/in.npz") as z:
        index = {tuple(rc): i for i, rc in enumerate(z["at"])}
        s = np.array([index[rc] for rc in zip(*probe.squares, strict=True)])
        if lowland:
            distance = lowland_distance(probe.squares, fields["elevation"][probe.at], z["p_to_channel"][s])
        else:
            with np.load(data / "out/ways-29e2a945.npz") as ways:
                distance = streams(ways, probe.squares)
    way, drain, slope = (fields[k][probe.at].astype(float) for k in ("part_to_hollow", "part_drain", "part_slope"))
    if way.shape != (len(distance), 5) or not np.all(np.isfinite([way, drain, slope])) or not np.all(way > 0):
        raise ValueError("bad drainage on a terrain part")
    cell = np.repeat(np.arange(len(distance)), way.shape[1])
    with np.load(data / "out/in.npz") as z:
        ground, _ = nation.take(z, s)
        p, past = nation.take(z, s[cell])
        spare = (z["k_pr"][s] - z["k_sun" if sun else "k_pet"][s]).sum(1) / 365.25 / 1000

    # wold peat_ground.tight, with the undug distance for rock drainage.
    units = np.stack([fields[k][probe.at] for k in ("rock_unit", "drift_unit")])
    if not np.all(np.isfinite(units) & (units >= 0)):
        raise ValueError("missing geological unit")
    rock, drift = units.astype(int)
    drift[np.isin(drift, [DRIFT_UNITS.index(k) for k in LAID])] = 0
    own, below, down = flows(rock, drift)
    fall = slope.ravel() / (2 * distance[cell])
    tight = own[cell] * fall + np.minimum(below[cell] * fall, down[cell]) < spare[cell]
    # Local flow to a hollow uses its own length and effective slope (wold bog_set).
    tan = way * drain
    p = replace(p, to_channel=way.ravel(), slope=tan.reshape(-1, 1), tight=tight[:, None])

    def weather(age):
        k = past(age)
        return k | {"pet": k["pet"][int(sun)]}

    depths, lost = peat.bogs(p, weather, double_slope=rules.double_slope, **nation.month(20))
    if not np.isfinite(depths).all() or not lost < 1e-6:
        raise ValueError(f"peat growth failed, water residual {lost}")
    bog = depths[-1, 0].reshape(way.shape)
    print(profile, "tight parts", tight.sum(), "bog parts", (bog >= peat.BOG_M).sum(), "water residual", lost, flush=True)
    return Grown(0, np.array([0]), bog[None], np.zeros((1, len(s))), ground,
                 way=way, tan=tan,
                 evaporation=rules.evaporation, label="building, bog alone")


def paired(rows, year=200):
    """Check the three paired runs and print the release means and seed differences."""
    profiles = ("release", "sun_only", "integration")
    seeds = (1, 2, 3)
    by = {(r["profile"], r["seed"]): r for r in rows}
    if len(rows) != len(by) or set(by) != {(p, s) for p in profiles for s in seeds}:
        raise ValueError("expected one run per profile and seed")
    # The original nine rows predate river_file. Never mix them with a new run.
    if any("site" in r or "river_file" in r for r in rows) and {r.get("river_file") for r in rows} != {"britain-recorded-3f8ee24f.npz"}:
        raise ValueError("missing or mismatched river lines")
    for key in ("site", "young_end", "years", "bog", "slots"):
        if len({r.get(key) for r in rows}) != 1:
            raise ValueError(f"mixed {key}")
    for (profile, _), r in by.items():
        if r["hit_slot_cap"] or not r["grown_bog"] or r["double_slope"] != (profile == "integration"):
            raise ValueError("capped run or wrong ground")
        expected = "runs" if profile == "release" else "sun"
        # Before wold #79 the wrapper supplied sun for its own labelled weather.
        reported = r["wold_mapground_pet_form"]
        historical_sun = "river_file" not in r and "site" not in r and expected == "sun" and reported is None
        if r["pet_form"] != expected or (reported != expected and not historical_sun):
            raise ValueError("crossed evaporation")
    for zone in ("all", "bog", "off_bog"):
        print(zone, year, "release mean | sun only - release | integration - release | integration - sun only")

        if any(r["at"][str(year)][zone]["area_ha"] == 0 for r in rows):
            print("no paired shares, area (ha) by profile and seed",
                  [[by[p, s]["at"][str(year)][zone]["area_ha"] for s in seeds] for p in profiles])
            continue

        def values(profile, seed, zone=zone):
            z = by[profile, seed]["at"][str(year)][zone]
            return {k: z[k] for k in ("area_ha", "stems_ha", "ba_m2ha")} | z["share_pct"]

        for k in values("release", 1):
            release, sun, integration = np.array([[values(p, s)[k] for s in seeds] for p in profiles])
            delta = integration - release
            print(k, round(release.mean(), 3), *(np.round(d, 3) for d in (sun - release, delta, integration - sun)))
            if zone == "all" and rows[0].get("site") == "breckland" and k in ("beech", "oak", "pine"):
                spread = np.ptp(release)
                clear = delta.min() > spread or delta.max() < -spread
                print("  release range", round(spread, 3), "integration clear of seed range", bool(clear))


if __name__ == "__main__":
    import json
    import sys

    with open(sys.argv[1]) as f:
        runs = [json.loads(line) for line in f]
    for end in sorted({r["young_end"] for r in runs}):
        print("young end", end)
        paired([r for r in runs if r["young_end"] == end])
