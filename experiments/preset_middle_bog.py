"""Building #9. The box preset before and after 1 January 2027, side by side (preset_middle_bog.yaml).

uv run python experiments/preset_middle_bog.py gather OUT_DIR   sun_boxes.py's files, SITE-YOUNG-SEED-new|old.jsonl, into preset_middle_bog.jsonl
uv run python experiments/preset_middle_bog.py                  the tables

New: wet growth 0.3 on bog and 0.1 off it. Old: --wet-guess 0.3, on all wet ground."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).with_suffix(".jsonl")
YEARS, ENDS = ("100", "200", "300", "600"), ("low", "middle", "high")


def gather(folder):
    rows = []
    for f in sorted(Path(folder).glob("*-*-*-*.jsonl")):
        site, young, seed, wet = f.stem.split("-")
        r = json.loads(f.read_text().splitlines()[-1])
        if r["peak_slots"] >= r["slots"] or (r["site"], r["young"], r["seed"]) != (site, young, int(seed)) or (r.get("wet_guess") == 0.3) != (wet == "old"):
            raise ValueError(f"{f.name}: slots full, or not the run its name says")
        zones = {y: {k: {"ha": v["ha"], "trunk": v["trunk"]} for k, v in r["at"][y].items() if "," not in k} for y in YEARS}
        rows.append({"site": site, "young": young, "seed": int(seed), "wet": wet, "name": r["name"], "peak_slots": r["peak_slots"], "at": zones})
    HERE.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(len(rows), "runs")


def box(zones):
    ha = sum(v["ha"] for v in zones.values())
    return {k: sum(v["ha"] * v["trunk"][k] for v in zones.values()) / ha for k in next(iter(zones.values()))["trunk"]}


def share(t):
    return {k: 100 * v / sum(t.values()) for k, v in t.items()}


def tables():
    by = {(r["site"], r["young"], r["seed"], r["wet"]): r["at"] for r in map(json.loads, HERE.read_text().splitlines())}
    for site in dict.fromkeys(k[0] for k in by):
        seeds = sorted(k[2] for k in by if k[0] == site and k[1] == "middle" and k[3] == "new")
        print(f"\n==== {site}: trunk m2/ha, then % of it; old low, old high | new low, middle, high, all seed 1 | middle, seeds {seeds}, and its spread")
        for y in YEARS:
            cols = [by.get((site, e, 1, w)) for e, w in (("low", "old"), ("high", "old"), ("low", "new"), ("middle", "new"), ("high", "new"))]
            b = [box(c[y]) if c else None for c in cols]
            mid = [box(by[site, "middle", s, "new"][y]) for s in seeds]
            say = lambda v, d=1: " ".join("   -" if x is None else f"{x:5.{d}f}" for x in v)  # noqa: E731
            line = lambda v, m: f"{say(v[:2])} | {say(v[2:])} | {say(m)}  ({np.ptp(m):.1f})"  # noqa: E731
            print(f" year {y}  trunk    {line([sum(x.values()) if x else None for x in b], [sum(x.values()) for x in mid])}")
            s, sm = [share(x) if x else None for x in b], [share(x) for x in mid]
            for k in sorted(sm[0], key=lambda k: -np.mean([x[k] for x in sm])):
                if max([x[k] for x in sm] + [x[k] for x in s if x]) < 2 and k != "oak":
                    continue
                v, m = [x[k] if x else None for x in s], [x[k] for x in sm]
                lo, mi, hi = v[2:]
                mark = "" if None in (lo, mi, hi) else (" ends apart" if abs(hi - lo) > np.ptp(m) else " ends within seeds") + ("" if min(lo, hi) <= mi <= max(lo, hi) else ", middle outside")
                print(f"          {k:8} {line(v, m)}{mark}")
        print("  wet growth alone, new less old, m2/ha at year 200, and the most any kind moves:")
        for e in ("low", "high"):
            if (site, e, 1, "old") in by and (site, e, 1, "new") in by:
                o, n = by[site, e, 1, "old"]["200"], by[site, e, 1, "new"]["200"]
                print(f"   {e}: " + "; ".join(f"{z} pine {n[z]['trunk']['pine'] - o[z]['trunk']['pine']:+.1f} birch {n[z]['trunk']['birch'] - o[z]['trunk']['birch']:+.1f} alder {n[z]['trunk']['alder'] - o[z]['trunk']['alder']:+.1f} most {max(abs(n[z]['trunk'][k] - o[z]['trunk'][k]) for k in n[z]['trunk']):.1f}" for z in n))


if __name__ == "__main__":
    gather(sys.argv[2]) if sys.argv[1:2] == ["gather"] else tables()
