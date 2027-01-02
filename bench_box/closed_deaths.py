"""Death by growth beside the 'boxes' preset (issue 1), three seeds an arm: pine and birch from bare on Rannoch-like ground, oak and beech
on lowland ground, the Finnish control plots, twelve kinds mixed. Arms: base | table (deaths by ten-year growth as counted) | size (and
falling with thickness, oak's own count by size lent to all) | crown (crowded crowns half as wide again and nothing else, pine) |
leaf (leaf by trunk as measured, Forrester 2017, where weald's is more than a third off) | density (pine by diameter and stems per ha) | shaded (leaf at a given trunk falls with the leaf above it, and growth
with it: Didion 2009, canopy forclim2009, which reads no leaf_stem) | shaded_leaf (the same shade with the growth cut switched off).
Both use 2009 leaf for shade and to share caught light among trees; shaded_leaf's switch (A_CLGF 1e9) also
removes the crown-length factor beside the leaf ratio in the cut, so in a mixture it removes more than leaf lost.
Each run is a process of its own; a run that fails is printed and counted.
args: out.jsonl runs_side_by_side [arms, by comma]   env GUSTS=<npz, keys g50_9, gust_9_<seed>>"""
import json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

TEN = json.dumps({"growth_mean": 10})
ARMS = {"base": {}, "table": {"DEATHS": "growth_table", "ALSO": TEN},
        "size": {"DEATHS": "growth_table", "ALSO": TEN, "RATES": json.dumps({"GROWTH_DEATH_SIZE": 1.0})},
        "leaf": {"ALSO": json.dumps({"leaf_stem": "forrester2017"})},
        "shaded": {"ALSO": json.dumps({"canopy": "forclim2009", "leaf_stem": "off"})},
        "shaded_leaf": {"ALSO": json.dumps({"canopy": "forclim2009", "leaf_stem": "off"}), "RATES": json.dumps({"A_CLGF": 1e9})}}
if len(sys.argv) > 3:
    ARMS["density"] = {"ALSO": json.dumps({"leaf_stem": "forrester2017_density"})}
    ARMS = {k: ARMS[k] for k in sys.argv[3].split(",")}
LOW, LONG = {"PLACE": "lowland"}, "100,150,200,250,300"
HERE = Path(__file__).parent
jobs = []
for s in ("1", "2", "3"):
    for arm, env in ARMS.items():
        for e in ("low", "high"):
            jobs += [(arm, env | {"READ": "60,80,100,150,200"}, ["rannoch_ba.py", "pine", e, s]),
                     (arm, env | {"READ": "60,80,100"}, ["rannoch_ba.py", "birch", e, s]),
                     (arm, env, ["mix_cell.py", e, s])]
        jobs += [(arm, env | LOW | {"START": st, "READ": LONG}, ["rannoch_ba.py", "oak", "low", s]) for st in ("closed", "thick")]
        jobs += [(arm, env | LOW | {"START": "thick", "READ": LONG}, ["rannoch_ba.py", "beech", "low", s]),
                 (arm, env, ["finn_control.py", s])]
    if len(sys.argv) <= 3:
        jobs.append(("crown", {"RATES": json.dumps({"CROWN_CROWDED": 0.675}), "READ": "60,80,100"}, ["rannoch_ba.py", "pine", "low", s]))


SIDE = int(sys.argv[2])
CORES = Queue()
for i in range(SIDE):  # two cores a run: JAX otherwise starts threads for every core of the host, past a container's cap
    CORES.put(f"{2 * i},{2 * i + 1}")


def one(job):
    arm, env, args = job
    on = CORES.get()
    try:
        return measured(arm, env, args, on)
    finally:
        CORES.put(on)


def measured(arm, env, args, on):
    out = subprocess.run(["taskset", "-c", on, sys.executable, str(HERE / args[0]), *args[1:]], env=os.environ | env, capture_output=True, text=True)
    rows = [json.loads(x) for x in out.stdout.splitlines() if x.startswith("{")]
    if out.returncode or not rows:
        print("FAILED", arm, args, out.stderr[-300:], flush=True)
        return None
    return {"bench": args[0], "kind": args[1] if args[0] == "rannoch_ba.py" else "", "arm_name": arm} | rows[-1]


with ThreadPoolExecutor(SIDE) as pool:
    got = list(pool.map(one, jobs))
Path(sys.argv[1]).write_text("".join(json.dumps(r) + "\n" for r in got if r))
print(f"{sum(r is not None for r in got)} of {len(jobs)} runs", flush=True)
sys.exit(any(r is None for r in got))
