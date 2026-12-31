"""How much light reaches the floor of an opening in a wood, against weald's full light (experiments/gap_light.yaml).
Straight rays from the floor through leaf held between crown base and tree top, round one square opening.
Run from the root: uv run python experiments/gap_light.py check | inputs | size | heights | seen"""
import json
import sys

import numpy as np

CENTRAL = dict(width=30.0, height=20.0, leaf=5.0, crown=0.5, angle="round", diffuse=0.55, sky="even", lat=54.0, crowns=False)


def sun(lat, days=12, hours=24, first=91, span=183):
    """Unit vectors to the sun, April to September if not told, weighted by beam on level ground (clear air, Meinel's 0.7^(AM^0.678))."""
    day = first + (np.arange(days) + 0.5) * span / days
    hour = (np.arange(hours) + 0.5) * 2 * np.pi / hours - np.pi
    dec = np.radians(23.45) * np.sin(2 * np.pi * (284 + day) / 365)[:, None]
    phi = np.radians(lat)
    up = np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.cos(hour)
    east = -np.cos(dec) * np.sin(hour) * np.ones_like(up)
    north = np.cos(phi) * np.sin(dec) - np.sin(phi) * np.cos(dec) * np.cos(hour)
    v = np.stack([east, north, up], -1).reshape(-1, 3)
    v = v[v[:, 2] > 0.01]
    w = v[:, 2] * 0.7 ** (v[:, 2] ** -0.678)
    return v, w / w.sum()


def sky(rings, sectors, kind="even"):
    """Directions and weights on a level surface. even: one brightness; overcast: CIE, (1 + 2 cos zenith) / 3."""
    mu = np.sqrt((np.arange(rings) + 0.5) / rings)  # equal shares of cosine-weighted sky
    az = (np.arange(sectors) + 0.5) * 2 * np.pi / sectors
    m, a = (x.ravel() for x in np.meshgrid(mu, az, indexing="ij"))
    s = np.sqrt(1 - m**2)
    w = np.ones_like(m) if kind == "even" else (1 + 2 * m) / 3
    return np.stack([s * np.cos(a), s * np.sin(a), m], -1), w / w.sum()


def crown_map(height, base, seed=0, cell=0.5, trees=16, space=7.0):
    """Leaf density over the wood's mean, in egg-shaped crowns touching at their widest, on a repeating block."""
    rng = np.random.default_rng(seed)
    side = trees * space
    n = round(side / cell)
    x = (np.arange(n) + 0.5) * cell
    nz = 40
    z = (np.arange(nz) + 0.5) / nz * 2 - 1
    out = np.zeros((n, n, nz), bool)
    for i in range(trees):
        for j in range(trees):
            cx, cy = (np.array([i, j]) + 0.5 + rng.uniform(-0.2, 0.2, 2)) * space
            dx, dy = (np.abs((x - c + side / 2) % side - side / 2) for c in (cx, cy))
            r2 = (dx[:, None] ** 2 + dy[None] ** 2) / (space / 2) ** 2
            out |= r2[..., None] + z**2 < 1
    return out / out.mean(), side, cell


def reach(points, z0, dirs, c, steps, dens=None):
    """Share of the light along each direction that reaches each point (P, D)."""
    base = c["height"] * (1 - c["crown"])
    lo = max(base, z0)
    if lo >= c["height"]:
        return np.ones((len(points), len(dirs)))
    dz = (c["height"] - lo) / steps
    a = c["leaf"] / (c["height"] - base)
    mu = dirs[:, 2]
    shadow = 0.5 if c["angle"] == "round" else mu
    run = dirs[:, :2] / mu[:, None]
    tau = np.zeros((len(points), len(dirs)))
    for k in range(steps):
        z = lo + (k + 0.5) * dz
        xy = points[:, None] + run[None] * (z - z0)
        wood = (xy**2).sum(-1) > c["width"] ** 2 / 4 if c.get("disc") else (np.abs(xy) > c["width"] / 2).any(-1)
        if dens is not None:
            block, side, cell = dens
            i = ((xy % side) / cell).astype(int) % block.shape[0]
            wood = wood * block[i[..., 0], i[..., 1], min(int((z - base) / (c["height"] - base) * block.shape[2]), block.shape[2] - 1)]
        tau += wood * (a * dz * shadow / mu)
    return np.exp(-tau)


def floor_light(z0=0.0, grid=12, rings=16, sectors=48, steps=40, days=12, hours=24, **over):
    c = CENTRAL | over
    x = ((np.arange(grid) + 0.5) / grid - 0.5) * max(c["width"], 7.0)  # a closed wood is read over one crown's space
    pts = np.stack(np.meshgrid(x, x, indexing="ij"), -1).reshape(-1, 2)
    dens = crown_map(c["height"], c["height"] * (1 - c["crown"])) if c["crowns"] else None
    out = {}
    for name, (d, w) in {"sky": sky(rings, sectors, c["sky"]), "sun": sun(c["lat"], days, hours)}.items():
        out[name] = np.concatenate([reach(some, z0, d, c, steps, dens) @ w for some in np.array_split(pts, 1 + len(pts) * len(d) // 400_000)])
    light = c["diffuse"] * out["sky"] + (1 - c["diffuse"]) * out["sun"]
    return {"mean": light.mean(), "sky": out["sky"].mean(), "sun": out["sun"].mean(), "least": light.min(), "most": light.max()}


def facing_squares(width, height):
    """View factor between two facing equal squares: the share of an even sky an opening with opaque walls lets to its floor."""
    x = width / height
    r = np.sqrt(1 + x * x)
    return 2 / (np.pi * x * x) * (np.log((1 + x * x) / np.sqrt(1 + 2 * x * x)) + 2 * x * r * np.arctan(x / r) - 2 * x * np.arctan(x))


def closed_even(tau, n=200000):
    """2 E3(tau) by the midpoint rule on 2 mu exp(-tau / mu)."""
    mu = (np.arange(n) + 0.5) / n
    return float((2 * mu * np.exp(-tau / mu)).mean())


def check():
    wall = dict(leaf=1e5, crown=1.0, diffuse=1.0)
    v, w = sun(54.0)
    shift = np.abs(v[:, :2] / v[:, 2:]) * 20.0
    lit = float((np.clip(1 - shift / 30.0, 0, None).prod(-1) * w).sum())
    print("grid x      closed wood    opaque, sky    opaque, sun   (error against exact)")
    for m in (1, 2, 4, 8):
        q = dict(grid=6 * m, rings=8 * m, sectors=24 * m, steps=10 * m)
        got = floor_light(width=0.0, **q | dict(grid=2))["sky"], floor_light(**wall, **q)["sky"], floor_light(**wall, **q)["sun"]
        want = closed_even(2.5), facing_squares(30.0, 20.0), lit
        print(m, *(f"{a:.4f} ({a - b:+.4f})" for a, b in zip(got, want)), " exact", *(f"{b:.4f}" for b in want))


def inputs():
    arms = {"central": {}, "trees 10 m": dict(height=10.0), "trees 15 m": dict(height=15.0), "trees 25 m": dict(height=25.0), "trees 30 m": dict(height=30.0),
            "leaf area 3": dict(leaf=3.0), "leaf area 7": dict(leaf=7.0), "crown 0.3": dict(crown=0.3), "crown 0.7": dict(crown=0.7),
            "flat leaves": dict(angle="flat"), "diffuse 0.45": dict(diffuse=0.45), "diffuse 0.7": dict(diffuse=0.7), "overcast sky": dict(sky="overcast"),
            "50 N": dict(lat=50.0), "58 N": dict(lat=58.0), "separate crowns": dict(crowns=True),
            "all light, 20 m": dict(leaf=3.0, crown=0.7, lat=50.0, sky="overcast", crowns=True), "all dark, 20 m": dict(leaf=7.0, crown=0.3, lat=58.0)}
    from weald.processes import rates
    print("weald, empty stand:", float(rates.layered_beer_lambert(np.zeros(48))[1]))
    for name, a in arms.items():
        print(f"{name:18s}", {k: round(float(v), 3) for k, v in floor_light(**a).items()})
    print("closed wood, leaf area 5; weald", round(float(np.exp(-rates.K_LATT * 2 * 5.0)), 4))
    for name, a in {"even": {}, "flat leaves": dict(angle="flat"), "separate crowns": dict(crowns=True)}.items():
        print(f"{name:18s}", round(float(floor_light(width=0.0, **a)["mean"]), 4))


def size():
    for name, a in {"central": {}, "all light": dict(leaf=3.0, crown=0.7, lat=50.0, sky="overcast"), "all dark": dict(leaf=7.0, crown=0.3, lat=58.0)}.items():
        for k in (0.5, 1, 1.5, 2, 3, 5, 8, 12, 16, 24):
            r = floor_light(width=20.0 * k, grid=24, rings=24, **a)
            print(f"{name:10s} {k:4} tree heights {(20 * k) ** 2 / 1e4:6.2f} ha  mean {r['mean']:.3f}")


def heights():
    """Light by height over the opening's floor, one number for each of weald's 1 m layers (middle) and the floor."""
    out = {}
    for name, a in {"central": {}, "light": dict(leaf=3.0, crown=0.7, lat=50.0, sky="overcast"), "dark": dict(leaf=7.0, crown=0.3, lat=58.0)}.items():
        out[name] = [float(floor_light(z0=z, **a)["mean"]) for z in [0.0, *(np.arange(48) + 0.5)]]
    print(json.dumps(out))


def seen():
    """Against measured light (openings-light-1.md): Madingley's clearing by its two kinds of light, Suserup's gap by its shape."""
    print("Madingley, 20 m round, near the centre. Measured July, Aug, Sept: sky 0.26 0.22 0.20 (photograph 0.26), sun 0.04 0.03 0.004 (0.04 0.04 0.02)")
    at = np.zeros((1, 2))
    for tall in (12.0, 15.0, 18.0, 20.0, 22.0, 25.0):
        c = CENTRAL | dict(width=20.0, disc=True, height=tall, lat=52.2)
        d, w = sky(32, 96)
        months = [sun(52.2, 8, 96, first, 31) for first in (182, 213, 244)]
        print(f"  trees {tall:4.0f} m: sky {(reach(at, 0.0, d, c, 80) @ w)[0]:.2f}  sun", *(f"{(reach(at, 0.0, v, c, 80) @ u)[0]:.3f}" for v, u in months))
    north = np.array([36, 15, 11, 7, 4, 2, -3, -6, -9, -12, -17, -22.0])
    got = np.array([3.2, 9.0, 10.5, 9.8, 12.4, 12.3, 4.1, 6.6, 5.8, 4.4, 1.1, 0.5])
    print("Suserup, trees 31 m, 14-30 June, ball sensors; each line over its own mean, north 36 m to south 22 m")
    print("  measured      ", (got / got.mean()).round(2))
    pts = np.stack([0 * north, north], -1)
    for wide in (18.0, 24.0):
        c = CENTRAL | dict(width=wide, disc=True, height=31.0, lat=55.4)
        (d, w), (v, u) = sky(32, 96), sun(55.4, 4, 96, 165, 17)
        per = lambda q, x: x / q[:, 2]  # a ball sees a ray whatever its slope  # noqa: E731
        lit = 0.55 * reach(pts, 0.6, d, c, 80) @ per(d, w) + 0.45 * reach(pts, 0.6, v, c, 80) @ per(v, u)
        n, s = (north > 0) & (north < 12), (north < 0) & (north > -13)
        print(f"  lab, {wide:.0f} m wide", (lit / lit.mean()).round(2), "agreement r", round(float(np.corrcoef(lit, got)[0, 1]), 2),
              "north/south within 12 m:", round(float(lit[n].mean() / lit[s].mean()), 2), "measured", round(float(got[n].mean() / got[s].mean()), 2))


if __name__ == "__main__":
    {"check": check, "inputs": inputs, "size": size, "heights": heights, "seen": seen}[sys.argv[1]]()
