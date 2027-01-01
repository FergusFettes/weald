"""Building #1. A toy stand, one kind and one age, outside weald: do tall thin trees come out if crowded crowns lose their shaded leaf and the climb is spared? (toy_stand.yaml)

uv run python experiments/toy_stand.py [PICTURE.svg]     every number of the report; the picture sets a leading oak beside a crowded one
"""
import sys
from dataclasses import dataclass, replace

import numpy as np

CLASSES, LAYER = 40, 0.1  # trees a plot, metres
# 2005-06 and 2018-19, Saarinen 2022 tables 1 and 2: stems, cm and spread, m and spread, m2; then stems, cm, m2; wood put on, m3 a ha
PINE = {
    "control": (1336, 15.4, 4.6, 14.7, 2.6, 27.6, 1249, 18.7, 37.1, 156.3),
    "moderate below": (719, 17.6, 3.3, 15.9, 1.9, 18.3, 705, 22.2, 28.4, 143.0),
    "moderate above": (955, 15.3, 3.3, 15.3, 1.2, 18.5, 915, 19.3, 28.3, 138.3),
    "moderate systematic": (988, 14.8, 3.5, 14.6, 1.9, 18.2, 938, 18.8, 27.6, 126.6),
    "intensive below": (292, 19.3, 3.4, 16.5, 1.8, 8.9, 287, 26.4, 15.9, 87.9),
    "intensive above": (479, 15.1, 3.1, 14.8, 1.8, 9.1, 446, 21.1, 16.1, 81.4),
    "intensive systematic": (522, 14.8, 4.1, 14.7, 2.6, 8.7, 466, 20.8, 15.9, 83.1),
}
SPAN, CLIMB = 37 / 3, 4.93  # years; m in them, mean of the seven plots
# Kuehne 2013: m2 a plant, stems left a ha, leaders' cm, leaders' crown share, living trees counted
OAK = ((.325, 3370, 11.2, .46, 8), (.53, 3670, 9.8, .50, 14), (.84, 2980, 11.8, .54, 18), (1.42, 2150, 11.3, .51, 22),
       (2.28, 2130, 12.5, .60, 35), (3.73, 1490, 13.5, .64, 40), (6.0, 1130, 14.5, .65, 49), (9.8, 740, 17.8, .72, 52))
LEAD = 0.64


@dataclass(frozen=True)
class Kind:
    leaf: float  # m2 a m2 of a lone crown's shadow, or a m3 of it
    by_volume: bool
    width: tuple
    foot: tuple
    dim: float
    limit: float
    use: float  # g of stem a MJ
    sun: float  # usable MJ a m2 a year
    dense: float  # kg a m3
    k_light: float
    shed: bool = True
    spared: bool = True
    pressler: bool = True


PINES = Kind(5.8, False, (-.1797, .6267), (-1.8706, .7922), .63, .22, .35 * 1.13, 8.72 * .5 * 365.25 * .74, 420, .295)
OAKS = Kind(1.0, True, (-.3973, .7328), (-2.6635, 1.1522), .4, .08, .6, 11.3 * .5 * 365.25 * .78, 580, .087)


def lone(kind, d, h):
    """A lone tree's crown foot, m, and leaf, m2."""
    foot = np.minimum(np.exp(kind.foot[0] + kind.foot[1] * np.log(h)), .9 * h)
    shadow = np.pi / 4 * np.exp(2 * (kind.width[0] + kind.width[1] * np.log(d)))
    return foot, kind.leaf * shadow * (2 / 3 * (h - foot) if kind.by_volume else 1)


def light(kind, n, d, h, foot):
    """Light at each tree's top, light caught a tree (m2 of full light), and the height where the stand's light falls to the limit."""
    lowest, leaf = lone(kind, d, h)
    per_m = leaf / (h - lowest)
    z = np.arange(0, h.max() + LAYER, LAYER)
    held = np.clip(np.minimum(h, z[:, None] + LAYER) - np.maximum(foot, z[:, None]), 0, None) * per_m  # m2 a tree in each layer
    area = (held * n).sum(1) / 1e4
    above = np.r_[np.cumsum(area[::-1])[::-1][1:], 0]
    top, each = np.exp(-kind.dim * above), (1 - np.exp(-kind.dim * area)) / np.maximum(area, 1e-12)
    caught = (held * (top * each)[:, None]).sum(0)
    crown = np.exp(-kind.dim * np.interp(h, z, above + area))
    bottom = top * np.exp(-kind.dim * area)
    dark = np.nonzero(bottom < kind.limit)[0]
    return crown, caught, z[dark.max() + 1] if len(dark) else 0.0


def settle(kind, n, d, h):
    """The foot of every crown in a stand that has stood long enough to shed all it will."""
    foot = lone(kind, d, h)[0]
    for _ in range(200):
        rise = light(kind, n, d, h, foot)[2]
        if not kind.shed or rise <= foot.min() + 1e-9:
            break
        foot = np.minimum(np.maximum(foot, rise), h)
    return foot


def grow(kind, n, d, h, foot, climb, stems, steps):
    """One stand. climb: m in each step for a tree with a lit top; stems: a ha at the end of each step, lost thinnest first. Returns the last state and the wood put on, m3 a ha."""
    n, d, h, foot, wood = n.copy(), d.copy(), h.copy(), foot.copy(), 0.0
    for up, left, dt in zip(climb, stems, steps):
        lowest, leaf = lone(kind, d, h)
        foot = np.minimum(np.maximum(foot, lowest), h)
        if kind.shed:
            foot = np.minimum(np.maximum(foot, light(kind, n, d, h, foot)[2]), h)
        crown, caught, _ = light(kind, n, d, h, foot)
        pace = crown * (1 + kind.k_light) / (crown + kind.k_light)
        if not kind.spared:
            mean = caught / (kind.dim * leaf)
            pace = mean * (1 + kind.k_light) / (mean + kind.k_light)
        made = caught * kind.use * kind.sun * dt / 1000 / kind.dense  # m3 a tree
        rise, area = up * pace, np.pi / 4 * (d / 100)**2
        if kind.pressler:
            ring = made / (foot + (h - foot) / 2)
            ring = np.where(foot > 1.3, ring, ring * (h - 1.3) / (h - np.minimum(foot, 1.3)))
        else:
            ring = np.maximum((made / .5 - area * rise) / (h + rise), 0)
        d, h = 100 * np.sqrt((area + ring) * 4 / np.pi), h + rise
        wood += (made * n).sum()
        over = max(n.sum() - left, 0)
        for i in np.argsort(d):
            gone = min(over, n[i])
            n[i], over = n[i] - gone, over - gone
    return n, d, h, foot, wood


def quantiles():
    """Places in the crowd from thin to thick: the middles of CLASSES equal parts of a normal spread, by halving."""
    from statistics import NormalDist
    return np.array([NormalDist().inv_cdf((i + .5) / CLASSES) for i in range(CLASSES)])


def pine(kind, plot):
    n0, d0, sd, h0, sh, _, n1, *_ = PINE[plot]
    z, steps = quantiles(), np.r_[np.ones(12), SPAN - 12]
    d, h, n = np.maximum(d0 + sd * z, 3), np.maximum(h0 + sh * z, 3), np.full(CLASSES, n0 / CLASSES)
    nc, dc, sc, hc, shc, *_ = PINE["control"]
    first = settle(kind, np.full(CLASSES, nc / CLASSES), np.maximum(dc + sc * z, 3), np.maximum(hc + shc * z, 3)).min()
    foot = np.minimum(np.maximum(first if kind.shed else 0, lone(kind, d, h)[0]), h)
    left = n0 * (n1 / n0)**(np.cumsum(steps) / SPAN)
    return d, h, n, grow(kind, n, d, h, foot, CLIMB * steps / SPAN, left, steps)


def climb_oak(t):
    """Height of an unshaded oak, m, by years since planting at two years old: 0.76 at 2, then Booklet 34's class 8 by age."""
    return np.interp(t, [2, 18, 23, 28], [.76, 10.2, 12.5, 14.6])


def oak(kind, ring, deaths="even", spread=(.2, .1)):
    room, end, *_ = OAK[ring]
    t0 = np.interp(2.0, climb_oak(np.arange(2, 10, .01)), np.arange(2, 10, .01))
    t, z = np.r_[np.arange(t0, 24, .5), 24], quantiles()
    h, n = 2.0 * (1 + spread[1] * z), np.full(CLASSES, 1e4 / room / CLASSES)
    d = np.exp(-.3814 + 1.5553 * np.log(2.0)) * (1 + spread[0] * z)
    when = {"even": (t0, 24), "early": (t0, 12), "late": (12, 24)}[deaths]
    left = 1e4 / room * (end * room / 1e4)**np.clip((t[1:] - when[0]) / (when[1] - when[0]), 0, 1)
    return grow(kind, n, d, h, lone(kind, d, h)[0], np.diff(climb_oak(t)), left, np.diff(t))


def leaders(n, x):
    """Mean of x over the thickest LEAD of the living; classes run thin to thick, a class cut across counts in part."""
    w, need = np.zeros_like(n), LEAD * n.sum()
    for i in reversed(range(len(n))):
        w[i] = min(n[i], need)
        need -= w[i]
    return (w * x).sum() / w.sum()


def mean(n, x):
    return (n * x).sum() / n.sum()


ARMS = {"whole": {}, "leaf loss off": {"shed": False}, "height not spared": {"spared": False}, "Pressler off": {"pressler": False},
        "all three off": {"shed": False, "spared": False, "pressler": False}}


def show_pine(kind, name, full=True):
    gains, short, over, depth = {}, [], [], 0
    print(f"\npine, {name}\n  plot                  girth gained (measured) | over controls' | wood a year (measured) | trunk at end (measured) | crown share | m a cm")
    for plot, (_, d0, _, _, _, g0, _, d1, g1, v) in PINE.items():
        d, h_first, nn, (n, e, h, foot, wood) = pine(kind, plot)
        gains[plot], trunk = mean(n, e) - mean(nn, d), (n * np.pi / 4 * (e / 100)**2).sum()
        start = (nn * np.pi / 4 * (d / 100)**2).sum()
        share = mean(n, (h - foot) / h)
        depth = share if plot == "control" else depth
        short += [plot] if wood < .75 * v else []
        over += [plot] if trunk > 1.25 * g1 or trunk - start > 1.25 * (g1 - g0) else []
        if full:
            print(f"  {plot:21s} {gains[plot]:5.1f} ({d1 - d0:.1f})             {gains[plot] / gains['control']:4.2f} ({(d1 - d0) / 3.3:.2f})      {wood / SPAN:5.1f} ({v / SPAN:.1f})"
                  f"             {trunk:5.1f} ({g1})             {share:.2f}          {(mean(n, h) - mean(nn, h_first)) / gains[plot]:.2f}")
    want = {p: x[7] - x[1] for p, x in PINE.items()}
    near = [p for p in PINE if abs(gains[p] / want[p] - 1) <= .25]
    g = [gains[p] for p in PINE]
    order = g[0] < min(g[1:4]) and max(g[1:4]) < min(g[4:])
    bad = [p for p in PINE if p not in near]
    verdict = "pass" if order and not bad else "cannot tell" if bad and all(p in short for p in bad) and order else "fail"
    print(f"  mark 1: {verdict}; within a quarter {len(near)} of 7, order {'right' if order else 'wrong'}, wood over a quarter short in {len(short)}; "
          f"controls' crown share {depth:.2f} (0.30 to 0.45); too much trunk: {', '.join(over) or 'none'}")


def show_oak(kind, name, full=False, **how):
    d, share, h, trunk = (np.zeros(8) for _ in range(4))
    for i in range(8):
        n, e, top, foot, _ = oak(kind, i, **how)
        d[i], share[i], h[i], trunk[i] = leaders(n, e), leaders(n, (top - foot) / top), leaders(n, top), (n * np.pi / 4 * (e / 100)**2).sum()
    w = np.array([x[4] for x in OAK[:4]])
    inner, crown, cap = (w * d[:4]).sum() / w.sum(), (w * share[:4]).sum() / w.sum(), np.array([x[1] * np.pi / 4 * (x[2] / 100)**2 for x in OAK])
    thin = 100 * (1 - inner / d[7])
    print(f"oak, {name:34s} inner four {thin:3.0f} % thinner (38) {'pass' if abs(thin - 38) <= 10 else 'fail'} | crown {crown:.2f} (0.51), {share[7]:.2f} (0.72), rise {share[7] - crown:.2f} (0.21) "
          f"{'pass' if abs(crown - .51) <= .05 and abs(share[7] - .72) <= .05 else 'fail'} | leaders {h.min():.1f} to {h.max():.1f} m | rings over their trunk {(trunk > 1.25 * cap).sum()}")
    if full:
        for t, x, y in (("leaders, cm", d, [x[2] for x in OAK]), ("crown share", share, [x[3] for x in OAK]), ("trunk, m2", trunk, cap)):
            print(f"  {t:12s} " + " ".join(f"{a:5.2f}" if t == "crown share" else f"{a:5.1f}" for a in x) + "   measured" + (" at most " if t == "trunk, m2" else " ") + " ".join(f"{b:.2f}" if t == "crown share" else f"{b:.1f}" for b in y))


def picture(path):
    """A leading oak of the outermost ring beside one of the innermost, to one scale."""
    out, x = [], 110
    for ring, label in ((7, "1,020 planted a hectare"), (0, "30,780 planted a hectare")):
        n, d, h, foot, _ = oak(OAKS, ring)
        d, h, foot = leaders(n, d), leaders(n, h), leaders(n, foot)
        wide, s, ground = np.exp(OAKS.width[0] + OAKS.width[1] * np.log(d)), 24, 360
        out.append(f'<rect x="{x - d * s / 200:.1f}" y="{ground - foot * s:.1f}" width="{d * s / 100:.1f}" height="{foot * s:.1f}" fill="#7a5c3e"/>'
                   f'<ellipse cx="{x}" cy="{ground - (h + foot) / 2 * s:.1f}" rx="{wide / 2 * s:.1f}" ry="{(h - foot) / 2 * s:.1f}" fill="#4f8a5b"/>'
                   f'<text x="{x}" y="{ground + 20}">{label}</text><text x="{x}" y="{ground + 38}">{h:.1f} m tall, {d:.0f} cm thick</text><text x="{x}" y="{ground + 56}">crown {100 * (h - foot) / h:.0f} % of height</text>')
        x += 240
    open(path, "w").write('<svg xmlns="http://www.w3.org/2000/svg" width="460" height="430" font-family="sans-serif" font-size="13" text-anchor="middle"><rect width="460" height="430" fill="white"/>'
                          '<line x1="10" x2="450" y1="360" y2="360" stroke="#555"/>' + "".join(out) + "</svg>\n")


def power():
    """How a tree's gain in trunk area rises with its trunk area in the last step: slope over five fifths, as the librarian counts it in the reserves."""
    print("\npower of gain on trunk area, last year; reserves: oak 1.5, pine 0.7 on poor ground; no beech toy, for want of leaf by crown")
    for arm, off in ARMS.items():
        row = []
        for kind, name in ((PINES, "pine controls"), (OAKS, "oak innermost"), (OAKS, "oak outermost")):
            k = replace(kind, **off)
            n, d, h, foot, _ = pine(k, "control")[3] if kind is PINES else oak(k, 0 if name.endswith("innermost") else 7)
            live = n > 0
            n, d, h, foot = n[live], d[live], h[live], foot[live]
            _, e, *_ = grow(k, n, d, h, foot, [.3], [n.sum()], [1.0])
            a, g = d**2, e**2 - d**2
            five = np.array_split(np.arange(len(n)), 5)
            A, G = (np.array([mean(n[i], x[i]) for i in five]) for x in (a, g))
            on = G > 0
            row.append(f"{name} " + (f"{np.polyfit(np.log(A[on]), np.log(G[on]), 1)[0]:.2f}" if on.sum() >= 4 else "not countable") + (f" ({(~on).sum()} fifth stopped)" if not on.all() else ""))
        print(f"  {arm:18s} " + ", ".join(row))


def main():
    for arm, off in ARMS.items():
        show_pine(replace(PINES, **off), arm)
    print("\npine, beside the main case")
    for name, other in {"limit 0.09, black pine": {"limit": .09}, "limit 0.15": {"limit": .15}, "dimming 0.34": {"dim": .34}, "dimming 0.34, limit 0.09": {"dim": .34, "limit": .09}, "dimming 0.34, leaf loss off": {"dim": .34, "shed": False}, "light use 0.35": {"use": .35},
                        "leaf 2.8": {"leaf": 2.8}, "leaf 6.5": {"leaf": 6.5}}.items():
        show_pine(replace(PINES, **other), name, full=False)
    print()
    for arm, off in ARMS.items():
        for deaths in ("early", "late", "even"):
            show_oak(replace(OAKS, **off), f"{arm}, deaths {deaths}", full=deaths == "even", deaths=deaths)
    print("\noak, leaf limit by dimming by leaf, deaths even")
    for limit in (.04, .06, .08):
        for dim in (.4, .5, .6):
            for leaf in (.75, 1.0, 1.5):
                show_oak(replace(OAKS, limit=limit, dim=dim, leaf=leaf), f"limit {limit}, dimming {dim}, leaf {leaf}")
    for spread in ((.1, .05), (.3, .15)):
        show_oak(OAKS, f"first spread {spread}", spread=spread)
    power()
    if len(sys.argv) == 2:
        picture(sys.argv[1])


if __name__ == "__main__":
    main()
