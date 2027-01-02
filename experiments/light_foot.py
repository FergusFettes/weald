"""Building, issue 1. Grown trees stop where the light at their top is under that at their kind's lowest living leaf (light_foot),
and birch takes its measured leaf alone (leaf_stem forrester2017_birch). Forecast and record: light_foot.yaml.
GUSTS=<wold's Rannoch gusts> uv run python experiments/light_foot.py run out.jsonl SIDE_BY_SIDE
uv run python experiments/light_foot.py tell out.jsonl"""
import json
import os
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

ROOT = Path(__file__).parents[1]
LEAF = {"leaf_stem": "forrester2017_birch"}
NO_ASH = [["pine", 0.22], ["birch", 0.11], ["oak", 0.08]]
ARMS = {"base": {}, "foot": {"light_foot": "high"}, "middle": {"light_foot": [["pine", 0.155], ["birch", 0.095]]}, "low": {"light_foot": "low"},
        "leaf": LEAF, "both": LEAF | {"light_foot": "high"}, "both_no_ash": LEAF | {"light_foot": NO_ASH}}


def settings(arm, args):
    """The arm's settings, its (kind, light) pairs cut to the kinds the bench grows."""
    have = {"rannoch_ba.py": args[1:2], "finn_control.py": ["pine"]}.get(args[0])
    foot = ARMS[arm].get("light_foot")
    return {"leaf_stem": "off"} | ARMS[arm] | ({"light_foot": [x for x in foot if x[0] in have]} if have and isinstance(foot, list) else {})
LOWLAND = {"PLACE": "lowland", "START": "thick", "READ": "100,200"}


def jobs():
    for s in ("1", "2", "3"):
        for end in ("low", "high"):
            for a in ("base", "foot", "middle", "low"):
                yield a, {"READ": "60,80,100,150,200", "LOST": "1"}, ["rannoch_ba.py", "pine", end, s]
            for a in ("base", "foot", "leaf", "both"):
                yield a, {"READ": "40,60,80,100", "LOST": "1"}, ["rannoch_ba.py", "birch", end, s]
            for a in ("base", "foot", "leaf", "both", "both_no_ash"):
                yield a, {}, ["mix_cell.py", end, s]
        for a in ("base", "foot", "middle"):
            yield a, {}, ["finn_control.py", s]
    for kind in ("oak", "beech"):  # their light at the foot is no higher than the curve's own stop: must not move
        for a in ("base", "foot"):
            yield a, LOWLAND, ["rannoch_ba.py", kind, "low", "1"]


def run(out, side):
    cores = Queue()
    for i in range(side):  # two cores a run
        cores.put(f"{2 * i},{2 * i + 1}")

    def one(job):
        arm, env, args = job
        on = cores.get()
        try:
            got = subprocess.run(["taskset", "-c", on, sys.executable, str(ROOT / "bench_box" / args[0]), *args[1:]],
                                 env=os.environ | env | {"ALSO": json.dumps(settings(arm, args))}, capture_output=True, text=True)
        finally:
            cores.put(on)
        rows = [x for x in got.stdout.splitlines() if x.startswith("{")]
        if got.returncode or not rows:
            print("FAILED", arm, args, got.stderr[-400:], flush=True)
            return None
        bench = args[1] + " " + args[2] if args[0] == "rannoch_ba.py" else "mix " + args[1] if args[0] == "mix_cell.py" else "finn"
        return {"arm_name": arm, "bench": bench, "seed_n": int(args[-1]), "warned": "slot" in got.stderr.lower()} | json.loads(rows[-1])

    todo = list(jobs())
    with ThreadPoolExecutor(side) as pool:
        rows = list(pool.map(one, todo))
    Path(out).write_text("".join(json.dumps(r) + "\n" for r in rows if r))
    print(f"{sum(r is not None for r in rows)} of {len(todo)} runs", flush=True)
    return int(any(r is None for r in rows))


def tell(path):
    got = defaultdict(lambda: defaultdict(list))
    for r in sorted((json.loads(x) for x in open(path)), key=lambda r: r["seed_n"]):
        at = r.get("at") or {"13": {k: round(r["end"][k] - r["start"][k], 1) for k in ("ba", "m3", "h")} | {"stems": r["end"]["stems"], "floor_light": r["end"]["floor_light"]}}
        for year, row in at.items():
            got[r["bench"], year][r["arm_name"]].append(row)
    for (bench, year), arms in got.items():
        print(f"\n{bench}, year {year}")
        for arm, rows in arms.items():
            keys = [k for k in ("ba_ha", "stems7_ha", "stems_ha", "qmd", "top_h", "floor_light", "dead_ba", "ba", "m3", "stems", "whole_share", "kinds_5pct_whole") if k in rows[0]]
            print(f"  {arm:12}", {k: [r[k] for r in rows] for k in keys})


if __name__ == "__main__":
    sys.exit(run(sys.argv[2], int(sys.argv[3])) if sys.argv[1] == "run" else tell(sys.argv[2]))
