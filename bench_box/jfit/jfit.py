"""The joint fit, self-running on the box. python jfit.py <workdir> <weald tree> <parallel>
Phase 1: 120 Latin-hypercube sets; phase 2: 60 around the 5 best; phase 3: best set at seeds 2 and 3. Every run a line in runs.jsonl;
scores in scores.jsonl; DONE at the end. Resumable: runs already in runs.jsonl are not repeated."""
import json, os, queue, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np

W, TREE, PAR = sys.argv[1], sys.argv[2], int(sys.argv[3])
C = json.load(open(f"{W}/classes.json"))
GYC = {k: v["gyc"] for k, v in json.load(open(f"{W}/gyc.json")).items()}
SPACE = {"m_oak": (0.7, 1.3), "m_beech": (0.7, 1.3), "m_pine": (0.7, 1.3), "share": (0.3, 1.0), "slow_dd": (0.01, 0.06),
         "stress_p": (0.02, 0.15), "crowd_k": (0.0, 0.4), "ke1": (0.5, 2.0)}
KEYS = list(SPACE)
FITC = [k for k, v in C.items() if v["set"] == "fit"]
UV = ["uv", "run", "--project", "/work/weald", "--no-sync", "--with-editable", TREE, "python", "-I"]
ENV = os.environ | {"PATH": "/root/.local/bin:" + os.environ["PATH"], "JAX_PLATFORMS": "cpu", "OMP_NUM_THREADS": "1",
                    "XLA_PYTHON_CLIENT_PREALLOCATE": "false", "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"}
RUNS = f"{W}/runs.jsonl"
CORES = queue.Queue()  # each run pinned to its own two cores (taskset), which keeps jax to about 20 threads
for i in range(PAR):
    CORES.put(f"{2 * i}-{2 * i + 1}")
done = {}
if os.path.exists(RUNS):
    for l in open(RUNS):
        d = json.loads(l)
        if "error" not in d["out"]:
            done[(d["set"], d["task"], d["seed"])] = d["out"]


def tasks(seed):
    t = [(f"class:{c}", ["bench_box/stand_total.py", C[c]["kind"], str(seed), str(C[c]["planted"])], {"K": "8", "GYC": str(GYC[c]), "T_MEAN": "9"}) for c in FITC]
    t.append(("lone:oak", ["bench_box/spacing_look.py", "oak", str(seed), "11.12"], {}))
    t += [(f"closed:{k}", ["bench_box/closed_yearly.py", k, str(seed)], {"ENTRY": "candidate", "K": "8", "GUSTS": "/root/tmp/bench-gusts.npz"})
          for k in ("beech", "oak", "pine", "birch")]
    return t


def run_one(sid, fit, name, args, env, seed):
    if (sid, name, seed) in done:
        return
    cores = CORES.get()
    try:
        p = subprocess.run(["taskset", "-c", cores] + UV + args, cwd=TREE, env=ENV | env | {"FIT": json.dumps(fit)}, capture_output=True, text=True)
    finally:
        CORES.put(cores)
    lines = [l for l in p.stdout.splitlines() if l.startswith("{")]
    out = json.loads(lines[-1]) if lines else {"error": p.stderr[-300:]}
    d = {"set": sid, "task": name, "seed": seed, "fit": fit, "out": out}
    with open(RUNS, "a") as f:
        f.write(json.dumps(d) + "\n")
    done[(sid, name, seed)] = out


def out_by(lo, hi, v, width):
    return (max(lo - v, 0) + max(v - hi, 0)) / width


def score(sid, seed=1):
    parts = {}
    for c in FITC:
        o = done.get((sid, f"class:{c}", seed), {})
        for t, (lo, hi) in C[c]["bounds"].items():
            if hi - lo < 0.1 * lo:  # no thinning yet: a point, held to +-5 %
                lo, hi = 0.95 * lo, 1.05 * lo
            v = o.get("at", {}).get(t, {}).get("total_ha", np.nan)
            parts[f"{c}@{t}"] = out_by(lo, hi, v, hi - lo)
    lo_ = done.get((sid, "lone:oak", seed), {}).get("at", {})
    parts["lone@20"] = out_by(14, 20, lo_.get("20", {}).get("qmd", np.nan), 6)
    parts["lone@40"] = out_by(27, 37, lo_.get("40", {}).get("qmd", np.nan), 10)
    ba = lambda k: [done.get((sid, f"closed:{k}", seed), {}).get("at", {}).get(y, [0, np.nan])[1] for y in ("100", "150", "200", "250", "300")]  # noqa: E731
    b, o, p, bi = ba("beech"), ba("oak"), ba("pine"), ba("birch")
    parts["closed:beech mean"] = out_by(34, 44, np.mean(b[1:]), 10)
    parts["closed:beech max"] = out_by(0, 47, max(b), 10)
    parts["closed:oak mean"] = out_by(30, 41, np.mean(o[1:]), 11)
    parts["closed:pine max"] = out_by(0, 56.5, max(p), 10)
    parts["closed:birch min"] = out_by(15, 1e9, min(bi), 10)
    parts = {k: (99.0 if np.isnan(v) else round(float(v), 3)) for k, v in parts.items()}
    return round(sum(parts.values()), 3), parts


def run_sets(sets, seed=1):
    jobs = [(sid, fit, *t, seed) for sid, fit in sets for t in tasks(seed)]
    with ThreadPoolExecutor(PAR) as ex:
        list(ex.map(lambda j: run_one(*j), jobs))
    with open(f"{W}/scores.jsonl", "a") as f:
        for sid, fit in sets:
            L, parts = score(sid, seed)
            f.write(json.dumps({"set": sid, "seed": seed, "loss": L, "fit": fit, "parts": parts}) + "\n")


def lhs(n, rng):
    u = (np.argsort(rng.random((len(KEYS), n)), axis=1).T + rng.random((n, len(KEYS)))) / n
    return [{k: round(float(SPACE[k][0] + u[i, j] * (SPACE[k][1] - SPACE[k][0])), 4) for j, k in enumerate(KEYS)} for i in range(n)]


rng = np.random.default_rng(20261226)
s1 = [(f"p1-{i:03d}", f) for i, f in enumerate(lhs(120, rng))]
run_sets(s1)
best = sorted(s1, key=lambda s: score(s[0])[0])[:5]
s2 = []
for i in range(60):
    b = best[i % 5][1]
    s2.append((f"p2-{i:03d}", {k: round(float(np.clip(b[k] + rng.normal(0, 0.12) * (SPACE[k][1] - SPACE[k][0]), *SPACE[k])), 4) for k in KEYS}))
run_sets(s2)
allsets = s1 + s2
top = min(allsets, key=lambda s: score(s[0])[0])
for sd in (2, 3):
    run_sets([top], seed=sd)
json.dump({"best": top[0], "fit": top[1], "loss": [score(top[0], sd)[0] for sd in (1, 2, 3)]}, open(f"{W}/best.json", "w"))
open(f"{W}/DONE", "w").write("done\n")
