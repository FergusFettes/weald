"""Building. Pine's leaf by thickness and stand trunk area (Forrester 2017 Table A.5 eq. 4) beside the preset.
args: sum | out.jsonl seed,seed [arm,arm] [bench,bench]   env GUSTS=<npz>   QUEUE=<command to put before each run> (three at a time)"""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from math import exp, pi

ONE_CORE = {"XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
ARMS = {"base": {}, "stand": {"ALSO": json.dumps({"leaf_stem": "forrester2017_stand"})},
        "thickness": {"ALSO": json.dumps({"leaf_stem": "forrester2017"})},
        "base_slots": {"ALSO": json.dumps({"slots": 4608})},
        "stand_slots": {"ALSO": json.dumps({"leaf_stem": "forrester2017_stand", "slots": 4608})}}
for _top in (30, 40):  # eq. 4's trunk area held at this many m2/ha beyond it
    ARMS[f"held{_top}"] = ARMS["stand_slots"] | {"RATES": json.dumps({"LEAF_STAND_HELD": [0.0, _top]})}
# eq. 4's projected needle area turned into half the needle's whole skin, 1.5 times larger
ARMS["skin"] = ARMS["stand_slots"] | {"RATES": json.dumps({"LEAF_STAND": {"pine": [-0.9469, 1.8664, 1.0326 * 1.5, -0.0536]}})}
# light use: GB_SCALE and GB_FALL (preset 1.4, 0.9)
for _name, _set in {"use1": (1.0, 0.9), "source": (1.0, 0.0), "use2": (2.0, 0.9), "use5": (5.0, 0.9), "flat14": (1.4, 0.0)}.items():
    ARMS[_name] = {"RATES": json.dumps(dict(zip(("GB_SCALE", "GB_FALL"), _set)))}
# everything as its source gives it: light use 0.35 g a MJ at 57 years falling 0.0051 a year with age, light cut for cold (cold_cut.py),
# own sunshine over the bench's 9.84; then one piece out at a time. _warm: the cold cut's mild end. finn_: Finland's own numbers.
for _place, _sun, _cold, _mild in (("", 8.55 / 9.84, 0.76, 0.83), ("finn_", 8.72 / 9.84, 0.74, 0.81)):
    for _name, _light in {"given": (_cold * _sun, 0.0051), "given_warm": (_mild * _sun, 0.0051), "no_age": (_cold * _sun, 0.0),
                          "no_cold": (_sun, 0.0051), "no_sun": (_cold, 0.0051)}.items():
        ARMS[_place + _name] = {"LIGHT_AGE": f"{_light[0]},{_light[1]},57"}
ARMS["use1_slots"] = ARMS["base_slots"] | ARMS["use1"]
# deaths by growth and size as counted, and the ends of growth_size.py
if os.path.exists(_ends := os.path.expanduser(os.environ.get("SIZE_ENDS", ""))):
    ARMS |= json.load(open(_ends))
LONG = "100,150,200,250,300"
BENCH = {
    "pine_low": ({"READ": "60,80,100,150,200"}, "rannoch_ba.py", "pine", "low"),
    "pine_high": ({"READ": "60,80,100,150,200"}, "rannoch_ba.py", "pine", "high"),
    "finn": ({}, "finn_control.py"),
    "mix_low": ({}, "mix_cell.py", "low"),
    "mix_high": ({}, "mix_cell.py", "high"),
    "oak": ({"PLACE": "lowland", "START": "thick", "READ": LONG}, "rannoch_ba.py", "oak", "low"),
    "oak_closed": ({"PLACE": "lowland", "START": "closed", "READ": LONG}, "rannoch_ba.py", "oak", "low"),
    "beech": ({"PLACE": "lowland", "START": "thick", "READ": LONG}, "rannoch_ba.py", "beech", "low"),
    "birch": ({"READ": "60,80,100"}, "rannoch_ba.py", "birch", "low"),
    "birch_high": ({"READ": "60,80,100"}, "rannoch_ba.py", "birch", "high"),
    "pine_made": ({"READ": "40,60,80,100", "LOST": "1"}, "rannoch_ba.py", "pine", "low"),
    "birch_made": ({"READ": "40,60,80,100", "LOST": "1"}, "rannoch_ba.py", "birch", "low"),
}


def by_hand():
    """Leaf of an even-sized stand, one-sided m2 a m2, and the share of light it catches at 0.5 a unit of leaf."""
    lines = {
        "present": lambda d, n, b: 0.51 * d**1.4,
        "eq3 thickness": lambda d, n, b: 1.0096 * exp(-2.0650) * d**1.7460,
        "eq4 +trunk": lambda d, n, b: 1.0326 * exp(-0.9469 - 0.0536 * b) * d**1.8664,
        "eq6 +stems": lambda d, n, b: 1.0350 * exp(-3.8863) * d**1.9074 * n**0.1812,
        "eq10 +age 100, trunk": lambda d, n, b: 1.0379 * exp(-0.6265 - 0.0405 * b) * d**1.9014 * 100**-0.1846,
    }
    for d in (15, 20, 25):
        for b in (20, 30, 40, 50, 60):
            n = b / (pi * (d / 200) ** 2)
            leaf = {k: n * f(d, n, b) / 1e4 for k, f in lines.items()}
            print(d, "cm", b, "m2/ha", {k: (round(v, 2), round(1 - exp(-v / 2), 2)) for k, v in leaf.items()})


def one(job):
    seed, arm, bench = job
    env, script, *args = BENCH[bench]
    out = subprocess.run([*os.environ.get("QUEUE", "nice").split(), sys.executable, f"bench_box/{script}", *args, seed], capture_output=True, text=True,
                         env=os.environ | ONE_CORE | env | ARMS[arm])
    if out.returncode:
        raise RuntimeError(f"{job}: {out.stderr[-500:]}")
    row = {"seed": seed, "arm_name": arm, "bench": bench} | json.loads(out.stdout.splitlines()[-1])
    print(json.dumps(row), flush=True)
    return row


if __name__ == "__main__":
    if sys.argv[1] == "sum":
        by_hand()
    else:
        pick = lambda i, d: sys.argv[i].split(",") if len(sys.argv) > i else list(d)  # noqa: E731
        jobs = [(s, a, b) for s in pick(2, "1") for b in pick(4, BENCH) for a in pick(3, ("base", "stand"))]
        with ThreadPoolExecutor(3) as pool:
            rows = list(pool.map(one, jobs))
        with open(sys.argv[1], "a") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
