"""Pattern targets for the synthetic gradient. Ranges are plausible bounds, not data: each is
labelled with its basis. Every target needs some forest, so a model that grows nothing meets none."""

from __future__ import annotations

from .harness import Target

PIONEERS = ("birch", "willow", "aspen", "pine", "juniper", "rowan")
MID = ("oak", "ash", "elm", "alder", "hazel")
LATE = ("beech", "lime", "yew", "holly")
CLOSED_BA = 22.0


def _row(sites, **want):
    for i, s in enumerate(sites):
        if all(abs(s.get(k, 0) - v) < 1e-9 for k, v in want.items()):
            return i
    return None


def gradient_targets(sites) -> list[Target]:
    out = []
    for i, s in enumerate(sites):
        if s.get("set") == "british" and s["soil_depth"] >= 1.0:
            out.append(Target(f"Britain {s['t_mean']:g} C {s['precip']} mm 1 m: closed forest", "ba_m2ha", CLOSED_BA, None,
                              where={"y": i}, src="lowland Britain at 550-700 mm on 1 m soil carries closed forest; "
                              f"BA >= {CLOSED_BA}, the lowest old-growth bound in huber2019projections Table S7 (Sion)"))
    sites = [s for s in sites if s.get("set") != "british"]
    temps = sorted({s["t_mean"] for s in sites})
    precs = sorted({s["precip"] for s in sites})
    depth = max(s.get("soil_depth", 1.0) for s in sites)
    warm_wet = _row(sites, t_mean=temps[-2] if len(temps) > 2 else temps[-1], precip=precs[-2] if len(precs) > 2 else precs[-1], soil_depth=depth)
    cold = _row(sites, t_mean=temps[0], precip=precs[-1], soil_depth=depth)
    dry = _row(sites, t_mean=temps[-1], precip=precs[0], soil_depth=depth)
    if warm_wet is not None:
        w = {"y": warm_wet}
        out += [
            Target("temperate mesic basal area", "ba_m2ha", 33, 55, where=w,
                   src="huber2019projections ch. 3 Table S7 p. 191, Basel (9.2 C, 784 mm, bucket 15 cm; old-growth "
                       "range, Schaffhausen the same): the nearest of its sites to the mesic cell"),
            Target("temperate mesic stems", "stems_ha", 200, 3000, where=w, src="prior: stems over 1.3 m"),
            Target("temperate mesic top height", "h_max_m", 25, 45, where=w, src="prior"),
            Target("temperate mesic dominant", "dominant", allowed=MID + LATE, where=w,
                   src="potential vegetation: late or mid-successional broadleaf"),
        ]
    if cold is not None:
        out.append(Target("cold end dominant", "dominant", allowed=PIONEERS, where={"y": cold},
                          src="treeline: birch, pine, juniper, willow"))
    if dry is not None:
        out.append(Target("warm dry dominant", "dominant", allowed=("pine", "oak", "juniper", "birch"),
                          where={"y": dry}, src="drought-tolerant: pine, oak"))
    return out
