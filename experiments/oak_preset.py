"""Building #9. The preset with oak's own young number, 0.0016 | 0.0046 | 0.015, beside the old, 0.0012 | 0.002 | 0.0028 (oak_preset.yaml).

uv run python experiments/oak_preset.py bench WOOD ARM SEED     WOOD lowland | lakes. ARM low | middle | high: the preset's ends, every kind;
    old: the middle with oak set back by name; p030, deaths_hi, deaths_lo: oak 0.015 alone, the rest at the middle, under young_p0 0.30 or
    young deaths as measured, beech's high or low (files into ~/tmp/oak-preset/bench)
uv run python experiments/oak_preset.py same A.npz B.npz        are two bench runs the same in every digit?
uv run python experiments/oak_preset.py gather                  the bench files, and sun_boxes.py's in ~/tmp/oak-preset/boxes/SITE-ARM-SEED.jsonl, into oak_preset.jsonl
uv run python experiments/oak_preset.py score                   the forecast's spans against the runs
uv run python experiments/oak_preset.py                         the tables, every seed; old runs from one_ruler_bench, preset_middle_bog, _2 and dry_loan.jsonl"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
OUT = Path(os.environ.get("OAK_OUT", Path.home() / "tmp/oak-preset"))
YEARS = ("100", "300", "600")
DARK = {"p030": {"young_p0": 0.30}, "deaths_hi": {"young_shade": "measured", "young_beech": "high"}, "deaths_lo": {"young_shade": "measured", "young_beech": "low"}}


def bench(wood, arm, seed, years=600):
    import oak_first as O
    O.OUT, O.OLD_OAK = OUT / "bench", arm == "old"
    ends = {"low": "low", "middle": "middle", "high": "high", "old": "middle"}
    O.ARMS[arm] = {"young_end": ends[arm]} if arm in ends else {"young_end": "middle", "young_m2": (("oak", 0.015),)} | DARK[arm]
    O.run(wood, arm, seed, years)


def same(a, b):
    a, b = np.load(a), np.load(b)
    off = [k for k in a.files if not np.array_equal(a[k], b[k])]
    print(f"{len(a.files)} arrays, {len(off)} differ: {off}")
    return not off


def box(zones):
    zones = {k: v for k, v in zones.items() if "," not in k}
    ha = sum(v["ha"] for v in zones.values())
    return {k: sum(v["ha"] * v["trunk"][k] for v in zones.values()) / ha for k in next(iter(zones.values()))["trunk"]}


def gather():
    rows = []
    for f in sorted((OUT / "bench").glob("*.npz")):
        z, (wood, arm, seed) = np.load(f), f.stem.split("-")
        if len(z["floor"]) < 600:
            continue
        if int(z["full"]) >= 4096:
            raise ValueError(f"{f.name}: slots full")
        names = [str(k) for k in z["names"]]
        rows.append({"place": f"bench {wood}", "arm": arm, "seed": int(seed), "at": {y: dict(zip(names, z["trunk"][int(y) - 10:int(y)].mean(0).round(6).tolist())) for y in YEARS}})
    for f in sorted((OUT / "boxes").glob("*.jsonl")):
        r, (site, arm, seed) = json.loads(f.read_text().splitlines()[-1]), f.stem.split("-")
        if r["peak_slots"] >= r["slots"] or (r["site"], r["seed"], r["years"]) != (site, int(seed), 600) or ("drought_b" in r["name"]) != arm.endswith("lent") or ("young_oak" in r["name"] or "boxes@c9e2930c" in r["name"]) != arm.startswith("old"):
            raise ValueError(f"{f.name}: slots full, or not the run its name says")
        rows.append({"place": f"box {site}", "arm": arm, "seed": int(seed), "oak_young": r.get("oak_young", 0.002), "name": r["name"], "at": {y: {k: round(v, 6) for k, v in box(r["at"][y]).items()} for y in YEARS}})
    (HERE / "oak_preset.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(len(rows), "runs")


def before():
    """Runs of the old preset, by place, arm and seed."""
    got = {}
    for r in map(json.loads, open(HERE / "one_ruler_bench.jsonl")):
        got[f"bench {r['wood']}", r["young"], r["seed"]] = r["trunk_m2_ha"]
    for f in ("preset_middle_bog", "preset_middle_bog_2", "dry_loan"):
        for r in map(json.loads, open(HERE / f"{f}.jsonl")):
            arm = {"new": "middle", "lent": "lent"}.get(r.get("wet", r.get("arm")))
            if arm and r.get("young", "middle") == "middle":
                got[f"box {r['site']}", arm, r["seed"]] = {y: box(r["at"][y]) for y in YEARS}
    for r in map(json.loads, open(HERE / "oak_preset.jsonl")):
        if r["arm"] in ("old", "oldlent") and r["seed"] > 3:
            got[r["place"], {"old": "middle", "oldlent": "lent"}[r["arm"]], r["seed"]] = r["at"]
    return got


def tables():
    new = {(r["place"], r["arm"], r["seed"]): r["at"] for r in map(json.loads, open(HERE / "oak_preset.jsonl"))}
    old = before()
    for place, arm in dict.fromkeys(k[:2] for k in new if not k[1].startswith("old")):
        print(f"\n==== {place}, {arm}")
        for tag, runs in (("old", old), ("new", new)):
            seeds = sorted(k[2] for k in runs if k[:2] == (place, arm) and (*k[:2], k[2]) in new)  # the same seeds, old and new
            if not seeds:
                print(f" {tag}: none stored")
                continue
            at = [runs[place, arm, s] for s in seeds]
            oak = {y: np.array([a[y]["oak"] for a in at]) for y in YEARS}
            ratio = oak["600"] / np.maximum(oak["300"], 1e-12)
            print(f" {tag} oak m2/ha, seeds {seeds}: " + " | ".join(f"{y}: " + " ".join(f"{v:.4g}" for v in oak[y]) + f" (mean {oak[y].mean():.4g})" for y in YEARS))
            print(f" {tag} oak's trunk at 600 over 300: " + " ".join(f"{v:.2f}" for v in ratio) + f"; of the means {oak['600'].mean() / max(oak['300'].mean(), 1e-12):.2f}")
            for y in YEARS:
                all_ = [sum(a[y].values()) for a in at]
                by = sorted(at[0][y], key=lambda k: -np.mean([a[y][k] for a in at]))
                show = by[:5] + (["oak"] if "oak" not in by[:5] else [])
                print(f"   {tag} {y}: trunk {np.mean(all_):.1f} | " + ", ".join(f"{k} {np.mean([a[y][k] for a in at]):.2f} [{min(a[y][k] for a in at):.2f}, {max(a[y][k] for a in at):.2f}] {np.mean([100 * a[y][k] / t for a, t in zip(at, all_)]):.1f} %" for k in show)
                      + f" | leads by seed: {' '.join(max(a[y], key=a[y].get) for a in at)}")
        pairs = [(old[place, arm, s]["600"], new[place, arm, s]["600"]) for s in sorted(k[2] for k in new if k[:2] == (place, arm)) if (place, arm, s) in old]
        if not pairs:
            continue
        print(f" new less old at 600, seed by seed, {len(pairs)} seeds: mean [least, most]")
        for k in dict.fromkeys(sorted(pairs[0][1], key=lambda k: -np.mean([b[k] for _, b in pairs]))[:4] + ["oak"]):
            d, p = np.array([b[k] - a[k] for a, b in pairs]), np.array([100 * (b[k] / sum(b.values()) - a[k] / sum(a.values())) for a, b in pairs])
            lead = [sum(max(x[i], key=x[i].get) == k for x in pairs) for i in (0, 1)]
            print(f"   {k:6} m2 {d.mean():+.2f} [{d.min():+.2f}, {d.max():+.2f}] | points of trunk {p.mean():+.1f} [{p.min():+.1f}, {p.max():+.1f}] | leads on {lead[0]} seeds, then {lead[1]} | old " + " ".join(f"{a[k]:.3g}" for a, _ in pairs) + " | new " + " ".join(f"{b[k]:.3g}" for _, b in pairs))
        top = sorted(pairs[0][1], key=lambda k: -np.mean([b[k] for _, b in pairs]))[:2]
        gap = [b[top[0]] - b[top[1]] for _, b in pairs]
        print(f"   {top[0]} over {top[1]}, new: {np.mean(gap):+.2f} [{min(gap):+.2f}, {max(gap):+.2f}]" + (", a tie" if min(gap) < 0 < max(gap) else ", leads"))


def score():
    """The forecast's spans against the mean of seeds 1 to 3, and of every seed run."""
    import re

    import yaml
    said = next(v for k, v in yaml.safe_load(open(HERE / "oak_preset.yaml")).items() if k.startswith("forecast"))
    dark = {"young_p0 0.30": "p030", "deaths as measured, beech high": "deaths_hi", "deaths as measured, beech low": "deaths_lo"}
    want = {(*k.split(", "), "middle")[:2]: v for k, v in said.items() if k.startswith(("box", "bench"))} | {("bench lowland", dark[k]): v for k, v in said["oak 0.015 alone, lowland bench"].items()}
    runs = {(r["place"], r["arm"], r["seed"]): r["at"] for r in map(json.loads, open(HERE / "oak_preset.jsonl"))}
    hit = {3: [0, 0], 5: [0, 0]}
    for (place, arm), spans in want.items():
        for k, text in spans.items():
            span = re.match(r"([\d.]+) \[([\d.]+), ([\d.]+)\]", text)
            if not span:
                continue
            guess, lo, hi = map(float, span.groups())
            line = []
            for top in (3, 5):
                at = [v for (p, a, s), v in runs.items() if (p.lower(), a) == (place.lower(), arm) and s <= top]
                got = np.mean([a["600"]["oak"] for a in at]) / np.mean([a["300"]["oak"] for a in at]) if " over " in k else np.mean([a["600"][k] for a in at])
                hit[top][0] += lo <= got <= hi
                hit[top][1] += 1
                line.append(f"{len(at)} seeds {got:.3g}" + ("" if lo <= got <= hi else " OUTSIDE"))
            print(f"{place}, {arm}: {k} said {guess:g} [{lo:g}, {hi:g}]; " + "; ".join(line))
    print("inside the span: " + "; ".join(f"seeds 1 to {t}, {a} of {b}" for t, (a, b) in hit.items()))


if __name__ == "__main__":
    if sys.argv[1:2] == ["bench"] and len(sys.argv) in (5, 6):
        bench(*sys.argv[2:4], *map(int, sys.argv[4:]))
    elif sys.argv[1:2] == ["same"]:
        sys.exit(0 if same(*sys.argv[2:4]) else 1)
    elif sys.argv[1:] == ["gather"]:
        gather()
    elif sys.argv[1:] == ["score"]:
        score()
    elif not sys.argv[1:]:
        tables()
    else:
        sys.exit(__doc__)
