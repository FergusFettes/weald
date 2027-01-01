"""Building #9. The lent drought slope in the dry boxes, all at once and by kind (dry_loan.yaml).

uv run python experiments/dry_loan.py gather DIR ...   sun_boxes.py's files, SITE-middle-SEED-ARM.jsonl, into dry_loan.jsonl
uv run python experiments/dry_loan.py                  the tables

ARM: new, as the preset has it | lent, lentbirch, lentashelm: these kinds on oak's slope, 1.23, in place of beech's."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).with_suffix(".jsonl")
ARMS = {"new": "", "lent": "kinds not counted", "lentbirch": "birch", "lentashelm": "ash and elm"}
KINDS, YEARS = ("oak", "pine", "beech", "birch", "ash", "elm", "alder"), ("50", "100", "200", "300", "600")


def gather(*folders):
    rows = []
    for f in sorted(f for d in folders for site in ("Breckland", "Wicken") for f in Path(d).glob(f"{site}-middle-*-*.jsonl")):
        site, young, seed, arm = f.stem.split("-")
        if arm not in ARMS:
            continue
        r = json.loads(f.read_text().splitlines()[-1])
        if r["peak_slots"] >= r["slots"] or (r["site"], r["young"], r["seed"]) != (site, young, int(seed)) or r["name"].partition(" bench: drought_b 1.23 for ")[2] != ARMS[arm]:
            raise ValueError(f"{f}: slots full, or not the run its name says")
        zones = {y: {k: {"ha": v["ha"], "trunk": v["trunk"], "oaks": v["stems"]["oak"]} | {q: v[q] for q in ("floor",) if q in v} for k, v in r["at"][y].items() if "," not in k} for y in YEARS}
        row = {"site": site, "seed": int(seed), "arm": arm, "name": r["name"], "peak_slots": r["peak_slots"], "at": zones}
        same = [x for x in rows if (x["site"], x["seed"], x["arm"]) == (site, int(seed), arm)]
        if not same:
            rows.append(row)
        elif any(v["trunk"] != zones[y][k]["trunk"] for y, z in same[0]["at"].items() for k, v in z.items()):
            raise ValueError(f"{f}: a second run of {site} {seed} {arm}, and another wood")
        elif "floor" in zones["50"]["mid_slope"]:
            same[0].update(row)  # the same wood, with light at its floor
    HERE.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(len(rows), "runs")


def mean(zones, f):
    return sum(v["ha"] * f(v) for v in zones) / sum(v["ha"] for v in zones)


def tables():
    rows = [json.loads(x) for x in HERE.read_text().splitlines()]
    for site in ("Breckland", "Wicken"):
        for arm in ARMS:
            own = sorted((r for r in rows if (r["site"], r["arm"]) == (site, arm)), key=lambda r: r["seed"])
            if not own:
                continue
            print(f"\n==== {site}, {ARMS[arm] or 'no kind'} moved to oak's slope; seeds {[r['seed'] for r in own]}")
            for y in YEARS:
                boxes, slopes = [list(r["at"][y].values()) for r in own], [[r["at"][y][k] for k in ("lower_slope", "mid_slope")] for r in own]
                share = np.array([[100 * mean(z, lambda v: v["trunk"][k]) / mean(z, lambda v: sum(v["trunk"].values())) for k in KINDS] for z in boxes])  # noqa: B023
                print(f" {y:>3} box, %: " + "  ".join(f"{k} {m:.1f} ({s:.1f})" for k, m, s in zip(KINDS, share.mean(0), np.ptp(share, 0), strict=True)))
                on = np.array([[mean(z, lambda v: v["trunk"][k]) for k in KINDS] for z in slopes])  # noqa: B023
                print("     slopes, m2/ha: " + "  ".join(f"{k} {v:.2f}" for k, v in zip(KINDS, on.mean(0), strict=True)) + f"; oak by seed {' '.join(f'{v:.2f}' for v in on[:, 0])}; oaks a ha {' '.join(f'{mean(z, lambda v: v['oaks']):.1f}' for z in slopes)}"
                      + "; floor, % " + " ".join(f"{100 * mean(z, lambda v: v['floor']):.1f}" if "floor" in z[0] else "-" for z in slopes))


if __name__ == "__main__":
    gather(*sys.argv[2:]) if sys.argv[1:2] == ["gather"] else tables()
