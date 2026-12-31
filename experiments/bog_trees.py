"""Building. Trees with and without the water of open bog on mapped bog, against the marks of bog_trees.yaml. The runs are sun_boxes.py --bog-water.

uv run python experiments/bog_trees.py RUNS.jsonl ..."""

import json
import sys

import numpy as np


def pool(r, keys):
    z = [r["at"]["200"][k] for k in keys if k in r["at"]["200"]]
    ha = sum(v["ha"] for v in z)
    return ha, {k: sum(v["ha"] * v["trunk"][k] for v in z) / ha for k in z[0]["trunk"]}, z


def moved(a, b):
    d = b - a
    return bool((np.all(d > 0) or np.all(d < 0)) and np.abs(d).min() > np.ptp(a))


def main(paths):
    rows = [json.loads(line) for path in paths for line in open(path)]
    by = {(r["site"], r["peat"], r["young"], r["arm"], r["bog_water"] + (f" at {r['wet_guess']}" if "wet_guess" in r else ""), r["seed"]): r for r in rows}
    if len(by) != len(rows) or any(r["peak_slots"] >= r["slots"] for r in rows) or len({r["name"].split(" changes")[0].split(" young")[0] for r in rows}) != 1:
        raise ValueError("a run twice, its slots full, or two presets")
    for site, peat, young in sorted({k[:3] for k in by}):
        arms = [a for a in (("warmth", "off"), ("warmth", "on"), ("warmth", "on at 0.3"), ("sun", "on")) if (site, peat, young, *a, 1) in by]
        runs = {a: [by[site, peat, young, *a, q] for q in (1, 2, 3)] for a in arms}
        names = list(runs[arms[0]][0]["at"]["200"])
        bogs = [n for n in names if n in ("bog", "mapped bog")]
        zones = {"bog": bogs, "off bog": [n for n in names if "," not in n and n not in bogs], "squares without bog": [n for n in names if n.endswith("no bog in the square")], "rest of squares with bog": [n for n in names if n.endswith(", bog in the square")]}
        print(f"\n{site}, {peat}, young {young}")
        total = {}
        for zone, keys in zones.items():
            if not keys:
                continue
            got = {a: [pool(r, keys) for r in rs] for a, rs in runs.items()}
            t = total[zone] = {a: np.array([sum(g[1].values()) for g in v]) for a, v in got.items()}
            water = {a: np.average([z["summer_m"] for z in v[0][2]], weights=[z["ha"] for z in v[0][2]]) for a, v in got.items()}
            print(f"  {zone}, {got[arms[0]][0][0]:.0f} ha; trunk m2/ha " + ", ".join(f"{' '.join(a)} {v.mean():.2f}{' *' if a != arms[0] and moved(t[arms[0]], v) else ''}" for a, v in t.items()) + "; summer water " + ", ".join(f"{v:.2f}" for v in water.values()))
            for k in got[arms[0]][0][1]:
                own = {a: np.array([g[1][k] for g in v]) for a, v in got.items()}
                share = {a: 100 * own[a] / t[a] for a in arms}
                if max(s.mean() for s in share.values()) >= 1 or max(v.mean() for v in own.values()) > 0.1:
                    print(f"     {k:8s} m2/ha " + ", ".join(f"{v.mean():.2f}{'*' if a != arms[0] and moved(own[arms[0]], v) else ''}" for a, v in own.items()) + "   % " + ", ".join(f"{v.mean():.1f}{'*' if a != arms[0] and moved(share[arms[0]], v) else ''}" for a, v in share.items()) + f"   on less off {' '.join(f'{x:+.1f}' for x in share[arms[1]] - share[arms[0]])}")
            rest = {a: np.array([sum(v for k, v in g[1].items() if k not in ("pine", "birch", "alder")) for g in v_]) for a, v_ in got.items()}
            if zone == "bog":
                print("     but pine, birch, alder, together: " + ", ".join(f"{v.mean():.2f}{'*' if a != arms[0] and moved(rest[arms[0]], v) else ''}" for a, v in rest.items()))
        if bogs:
            print("  bog over the rest of the box: " + ", ".join(f"{' '.join(a)} {np.mean(total['bog'][a] / total['off bog'][a]):.2f}" for a in arms) + ". Counted, deep peat over shallower soil: 0.48 and 0.61")


if __name__ == "__main__":
    main(sys.argv[1:])
