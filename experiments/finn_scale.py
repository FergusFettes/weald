"""Building. Run from the repository root with uv run python experiments/finn_scale.py."""
import json
import os
import subprocess
import sys

# GROWTH_DEATH_SCALE in processes/rates.py gives the lower bound and counted value.
# The midpoint is a derived sensitivity. A fresh process keeps overrides separate.
for seed in (1, 2, 3):
    for scale in (None, 0.5, 0.75, 1.0):
        env = dict(os.environ, YEARS="13", DEATHS="", ALSO="{}", RATES="{}")
        if scale is not None:
            env.update(DEATHS="growth_table", ALSO=json.dumps({"growth_mean": 10}),
                       RATES=json.dumps({"GROWTH_DEATH_SCALE": scale}))
        raw = subprocess.check_output(
            [sys.executable, "bench_box/finn_control.py", str(seed)], env=env, text=True)
        row = json.loads(raw.splitlines()[-1])
        print(json.dumps(row), flush=True)
