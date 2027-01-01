"""Building. Gusts met and stems felled in the boxes of sun_boxes.py, which keep neither (gales_boxes.yaml).

WOLD_RAW_PATH set; uv run --with WOLD python experiments/gales_boxes.py STORE LINES OUT.jsonl SITE SEED [--years 200]"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))


def main():
    import sun_boxes

    from weald.bench import common
    from weald.core.model import RAW

    p = argparse.ArgumentParser()
    for k in ("store", "lines", "out", "site"):
        p.add_argument(k)
    p.add_argument("seed", type=int)
    p.add_argument("--years", type=int, default=200)
    p.add_argument("--gust", type=float, default=1.0, help="every gust times this: 2 is the control that a felled tree is seen")
    a = p.parse_args()
    gusts, lost, land = {}, [], []
    ground, make = sun_boxes.ground, common.make

    def watched(args):
        g, mg, lib = ground(args)
        forcing = g.forcing

        def seen(years):
            f = forcing(years)
            if a.gust != 1:
                f = f | {"gust": f["gust"] * a.gust}
            v = np.asarray(f["gust"], float).reshape(len(years), -1)
            gusts.update({int(t): [float(np.nanmax(y)), float(np.nanmedian(y))] for t, y in zip(years, v, strict=True)})
            return f

        g.forcing = seen
        return g, mg, lib

    def counted(*args, **kw):
        r = make(*args, **kw)
        run = r.run

        def step(*b, **k):
            state, raw, area = run(*b, **k)
            for y in range(len(raw)):
                z = np.nan_to_num(np.asarray(raw[y], float))
                lost.append([z[..., RAW.index(c)].sum((0, 1, 2)) for c in ("felled", "deaths", "stems")])
                land.append(float(np.nansum(np.asarray(area[y], float))) / 1e4)
            return state, raw, area

        r.run = step
        return r

    sun_boxes.ground, common.make = watched, counted
    r = sun_boxes.run(argparse.Namespace(store=a.store, lines=a.lines, site=a.site, arm="sun", young="low", seed=a.seed, years=a.years, slots=3072, peat=None, lent=None, wet_guess=None, birch=None, bog_water=None, oak="old"))
    lost, gusts = np.array(lost), np.array([gusts[y] for y in range(a.years)])  # (years, felled | deaths | standing, kinds) stems in the box; (years, strongest | middle)
    late = lost[a.years // 2 :].sum(0)
    names = list(next(iter(r["at"][a.years].values()))["trunk"])
    out = {"site": a.site, "seed": a.seed, "years": a.years, "gust_times": a.gust, "name": r["name"], "peak_slots": r["peak_slots"], "slots": r["slots"],
           "gust_top": round(float(gusts[:, 0].max()), 1), "gust_middle_of_places_top": round(float(gusts[:, 1].max()), 1), "years_over_61": int((gusts[:, 0] > 61).sum()), "years_over_45": int((gusts[:, 0] > 45).sum()),
           "felled": round(float(lost[:, 0].sum()), 1), "deaths": round(float(lost[:, 1].sum())), "felled_late": round(float(late[0].sum()), 1), "deaths_late": round(float(late[1].sum())), "late_share_pct": round(100 * float(late[0].sum() / late[1].sum()), 4) if late[1].sum() > 0 else None,
           "trunk": {k: round(sum(z["ha"] * z["trunk"][k] for c, z in r["at"][a.years].items() if "," not in c) / sum(z["ha"] for c, z in r["at"][a.years].items() if "," not in c), 3) for k in names}, "ha": round(land[-1]), "standing_ha": round(float(lost[-1, 2].sum()) / land[-1], 1), "felled_ha_late": round(float(late[0].sum()) / land[-1], 4),
           "felled_by_kind": {k: round(float(v), 1) for k, v in zip(names, lost[:, 0].sum(0), strict=True) if v > 0}, "gusts": gusts.round(1).tolist()}
    if bad := [k for k, v in out.items() if isinstance(v, float) and not np.isfinite(v)] + ["gusts"] * (not np.isfinite(gusts).all()):
        raise ValueError(f"not numbers: {bad}; deaths a year {lost[:, 1].sum(1).tolist()}, hectares {land[-1]}")
    with open(a.out, "a") as f:
        f.write(json.dumps(out, allow_nan=False) + "\n")
    print({k: v for k, v in out.items() if k != "gusts"}, flush=True)


if __name__ == "__main__":
    main()
