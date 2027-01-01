"""Building. The pine and Finnish parts of closed_deaths, reading pine only at its mark.
GUSTS=<npz> uv run python experiments/pine_leaf_density.py >pairs.jsonl
GUSTS=<npz> uv run python experiments/pine_leaf_density.py wide >wide.jsonl
uv run python experiments/pine_leaf_density.py pairs.jsonl wide.jsonl prints paired rows in seed order.
"""
import json
import os
import subprocess
import sys

SETTINGS = ("off", "forrester2017_density")
SEEDS = (1, 2, 3)


def run(wide):
    benches = [["rannoch_ba.py", "pine", "high"]]
    if not wide:
        benches = [["rannoch_ba.py", "pine", "low"], *benches, ["finn_control.py"]]
    for seed in SEEDS:
        for setting in SETTINGS:
            config = {"leaf_stem": setting}
            if wide:
                config["slots"] = 3072
            env = os.environ | {"ALSO": json.dumps(config), "READ": "100"}
            for args in benches:
                print(seed, setting, *args, file=sys.stderr)
                result = subprocess.check_output([sys.executable, "bench_box/" + args[0], *args[1:], str(seed)], env=env, text=True)
                print(json.dumps({"setting": setting} | json.loads(result.splitlines()[-1])), flush=True)


def pairs(path):
    data = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if "at" in r:
                bench, row = r["end"], r["at"]["100"]
            else:
                bench = "finn"
                row = {k: round(r["end"][k] - r["start"][k], 1) for k in ("ba", "m3")}
                row |= {"stems": r["end"]["stems"], "dead_ba_yr": r["dead_ba_yr"]}
            data[bench, r["setting"], r["seed"]] = row
    for bench in sorted({b for b, _, _ in data}):
        print(bench)
        for key in data[bench, "off", 1]:
            base, changed = [[data[bench, setting, seed][key] for seed in SEEDS] for setting in SETTINGS]
            print(key, base, changed, [round(b - a, 3) for a, b in zip(base, changed)])


if __name__ == "__main__":
    if sys.argv[1:] in ([], ["wide"]):
        run(bool(sys.argv[1:]))
    else:
        for path in sys.argv[1:]:
            print(path)
            pairs(path)
