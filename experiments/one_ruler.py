"""Building. Shares of trunk with the young of every kind at the preset's low end, one ruler's middle, and the high end (one_ruler.yaml).

uv run python experiments/one_ruler.py"""

import json
from pathlib import Path

HERE = Path(__file__).parent
ENDS = ("low", "middle", "high")


def share(trunk):
    total = sum(trunk.values())
    return {k: 100 * v / total for k, v in trunk.items()}


def box(run):
    zones = [v for k, v in run["at"]["200"].items() if "," not in k]
    return {k: sum(v["ha"] * v["trunk"][k] for v in zones) for k in zones[0]["trunk"]}


def show(title, got, least):
    """got: end to a list of shares, one a seed."""
    print(f"\n{title}, % of trunk: low, middle, high")
    mean = {e: {k: sum(s[k] for s in got[e]) / len(got[e]) for k in got[e][0]} for e in ENDS}
    for k in sorted(mean["low"], key=lambda k: -max(mean[e][k] for e in ENDS)):
        lo, mid, hi = (mean[e][k] for e in ENDS)
        if max(lo, mid, hi) >= least:
            out = [not min(a[k], c[k]) <= b[k] <= max(a[k], c[k]) for a, b, c in zip(*(got[e] for e in ENDS), strict=True)]
            print(f"  {k:8} {lo:5.1f} {mid:5.1f} {hi:5.1f}" + (f"   middle outside its ends on {sum(out)} of {len(out)} seeds" if any(out) else ""))


def main():
    runs = [json.loads(line) for line in open(HERE / "one_ruler.jsonl")]
    if any(r["peak_slots"] >= r["slots"] for r in runs):
        raise ValueError("a stand was full")
    low = {r["site"]: r["trunk"] for r in map(json.loads, open(HERE / "gales_boxes.jsonl")) if r["years"] == 200}
    for site in ("Rannoch", "Lakes", "Fylde", "Breckland"):
        got = {r["young"]: [share(box(r))] for r in runs if r["site"] == site} | {"low": [share(low[site])]}
        show(f"{site}, 200 years, seed 1", got, 1.5)
    bench = [json.loads(line) for line in open(HERE / "one_ruler_bench.jsonl")]
    for wood in ("lowland", "lakes"):
        show(f"tree-lab's {wood}, 600 years, seeds 1 to 3", {e: [share(r["trunk_m2_ha"]["600"]) for r in bench if r["wood"] == wood and r["young"] == e] for e in ENDS}, 1.5)


if __name__ == "__main__":
    main()
