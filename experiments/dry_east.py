"""Building. GAP 21's table: pine and birch at Breckland and Wicken, birch on beech's drought slope / on oak's, by the sun (dry_east.yaml).

uv run python experiments/dry_east.py"""

import json
from pathlib import Path

HERE = Path(__file__).parent
FILES = {"Breckland": ("sun_boxes.jsonl", "birch_slope.jsonl"), "Wicken": ("dry_east.jsonl",)}


def shares(run, year):
    """Per cent of the box's trunk area by kind."""
    zones = [v for k, v in run["at"][year].items() if "," not in k]
    trunk = {k: sum(v["ha"] * v["trunk"][k] for v in zones) for k in zones[0]["trunk"]}
    total = sum(trunk.values())
    return {k: 100 * v / total for k, v in trunk.items()}


def main():
    for site, files in FILES.items():
        runs = [r for f in files for r in map(json.loads, open(HERE / f)) if r["site"] == site and r["arm"] == "sun" and r["peat"] == "today's map"]
        for young in ("low", "high"):
            both = [sorted((r for r in runs if r["young"] == young and r.get("birch_slope") == b), key=lambda r: r["seed"]) for b in (None, 1.23)]
            if any([r["seed"] for r in v] != [1, 2, 3] or any(r["peak_slots"] >= r["slots"] for r in v) for v in both):
                raise ValueError("wants seeds 1 to 3 on each slope, no stand full")
            for year in ("50", "100", "200"):
                got = [[shares(r, year) for r in v] for v in both]
                cell = {k: " / ".join(f"{sum(s[k] for s in v) / 3:.0f}" for v in got) for k in ("pine", "birch")}
                lead = [round(s["pine"] - s["birch"], 1) for s in got[1]]
                print(f"{site:9} {young:4} {year:>3} years: pine {cell['pine']}, birch {cell['birch']}; pine's lead on oak's slope, by seed {lead}")


if __name__ == "__main__":
    main()
