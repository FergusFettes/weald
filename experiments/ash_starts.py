"""Building #115. Cross the starts and heritabilities from ash_tolerance.yaml in the closed wood.

uv run python experiments/ash_starts.py run DIRECTORY
uv run python experiments/ash_starts.py table DIRECTORY > ash_starts.csv
"""
import csv
import json
import sys
from itertools import product
from pathlib import Path

STARTS = (0.01, 0.03, 0.05, 0.40)
H2 = (0.0, 0.2, 0.45)
SEEDS = (1, 2, 3)


def measures(year):
    ash = year["ash"]
    recruits, chance = year["born"]
    if not recruits or not ash["alive"]:
        raise ValueError("Cannot estimate a share without recruits and living ash")
    kinds = {k: v for k, v in year.items() if k != "born"}
    trunk = sum(v["trunk"] for v in kinds.values())
    return {
        "recruit_pct": 100 * chance,
        "living_pct": 100 * ash["spared"] / ash["alive"],
        "ash_trunk_pct": 100 * ash["trunk"] / trunk,
        "recruits": recruits,
        "ash_alive": ash["alive"],
        "stems_ha": sum(v["stems"] for v in kinds.values()),
        "trunk_m2_ha": trunk,
        **{f"{k}_trunk_pct": 100 * v["trunk"] / trunk for k, v in kinds.items() if k != "ash"},
    }


def table(directory):
    runs = {}
    for path in directory.glob("today-*.json"):
        row = json.loads(path.read_text())
        key = row["start"], row["h2"], row["seed"]
        if key in runs or (row["rule"], row["m"], row["slots"]) != ("today", 8, 4096):
            raise ValueError(f"Duplicate or incompatible run {path}")
        runs[key] = row["year"]
    writer = None
    for start, mark, h2, seed in product(STARTS, ("100", "300"), H2, SEEDS):
        fixed = measures(runs[start, 0.0, seed][mark])
        got = measures(runs[start, h2, seed][mark])
        delta = {k + "_change_pp": got[k] - fixed[k] for k in ("recruit_pct", "living_pct", "ash_trunk_pct")}
        result = dict(start=start, year=mark, h2=h2, seed=seed, **delta, **got)
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=list(result), lineterminator="\n")
            writer.writeheader()
        writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in result.items()})


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"]:
        import ash_waiting as wood
        import jax

        print(jax.devices(), flush=True)
        wood.OUT = Path(sys.argv[2])
        wood.run("today", SEEDS, h2s=H2, starts=STARTS)
    elif sys.argv[1:2] == ["table"]:
        table(Path(sys.argv[2]))
    else:
        sys.exit(__doc__)
