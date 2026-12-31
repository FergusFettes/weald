"""Birch on beech's drought slope and on oak's, by the sun (birch_slope.yaml).

uv run python experiments/birch_slope.py experiments/sun_boxes.jsonl experiments/birch_slope.jsonl"""

import json
import sys

import numpy as np


def main(files):
    rows = [json.loads(line) for f in files for line in open(f)]
    by = {(r["site"], r["young"], r.get("birch_slope"), r["seed"]): r for r in rows if r["arm"] == "sun" and r["peat"] == "today's map"}
    if any(r["peak_slots"] >= r["slots"] or r["pet_form"] != "sun" for r in by.values()):
        raise ValueError("slots full, or a crossed evaporation")

    def trunk(r, off_bog=False):
        z = [v for k, v in r["at"]["200"].items() if "," not in k and not (off_bog and k == "mapped bog")]
        ha = sum(v["ha"] for v in z)
        return {k: sum(v["ha"] * v["trunk"][k] for v in z) / ha for k in z[0]["trunk"]}

    for site, young in sorted({k[:2] for k in by if k[2]}):
        seeds = sorted(k[3] for k in by if k[:2] == (site, young) and k[2])
        old, new = ([trunk(by[site, young, b, q]) for q in seeds] for b in (None, 1.23))
        total = [np.array([sum(t.values()) for t in v]) for v in (old, new)]
        print(f"\n{site}, young {young}, seeds {seeds}: trunk {total[0].mean():.1f} to {total[1].mean():.1f} m2/ha")
        for k in old[0]:
            a, b = (100 * np.array([t[k] for t in v]) / s for v, s in zip((old, new), total, strict=True))
            d = b - a
            if max(a.mean(), b.mean()) >= 1:
                past = (np.all(d > 0) or np.all(d < 0)) and np.abs(d).min() > np.ptp(a)
                print(f"  {k:8s} {a.mean():5.1f} to {b.mean():5.1f}{'*' if past else ' '} ({' '.join(f'{x:+.1f}' for x in d)})")
        if site == "Rannoch":
            part = [np.mean([100 * t["pine"] / (t["pine"] + t["birch"]) for t in (trunk(by[site, young, b, q], True) for q in seeds)]) for b in (None, 1.23)]
            print(f"  pine of pine and birch off the bog {part[0]:.1f} to {part[1]:.1f} %; the Black Wood 65 and 77")


if __name__ == "__main__":
    main(sys.argv[1:])
