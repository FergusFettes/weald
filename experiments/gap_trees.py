"""Does side shade move weald's trees? bench_box/mix_cell.py from bare, calm, with and without the lab's light laid over
each 900 m2 stand by height (experiments/gap_light.yaml). Walls stay 20 m tall for the whole run.
Run from the root: uv run python experiments/gap_trees.py none|central|light|dark seed"""
import json
import os
import runpy
import sys
import tempfile
from dataclasses import replace

import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "experiments")
from gap_light import floor_light  # noqa: E402

from weald.processes import rates, registry  # noqa: E402

ARMS = {"central": {}, "light": dict(leaf=3.0, crown=0.7, lat=50.0, sky="overcast"), "dark": dict(leaf=7.0, crown=0.3, lat=58.0)}
arm, seed = sys.argv[1:3]
if arm != "none":
    side = np.array([floor_light(z0=z, **ARMS[arm])["mean"] for z in [0.0, *(np.arange(rates.N_LAYERS) + 0.5)]], np.float32)
    seen = {}
    old_light, old_budget = registry.get("light", "layered_beer_lambert"), rates.light_budget

    def light(tau):
        mid, floor = old_light.fn(tau)
        above = jnp.cumsum(tau[..., ::-1], -1)[..., ::-1] - tau
        seen["caught"] = (jnp.asarray(side[1:]) * jnp.exp(-above) * -jnp.expm1(-tau)).sum(-1)
        return mid * side[1:], floor * side[0]

    def budget(h, n, g, L, p, frac_ndim, floor, *rest):
        return old_budget(h, n, g, L, p, frac_ndim, 1 - seen["caught"], *rest)  # light the stand's own leaf catches

    registry.REGISTRY["light"]["layered_beer_lambert"] = replace(old_light, fn=light)
    rates.light_budget = budget
calm = os.path.join(tempfile.mkdtemp(), "calm.npz")
np.savez(calm, g50_9=30.0, **{f"gust_9_{seed}": np.zeros(30)})
os.environ |= {"GUSTS": calm, "READ": os.environ.get("READ", "20,50,100"), "START": "bare"}
print(json.dumps({"arm": arm}), end=" ")
sys.argv = ["bench_box/mix_cell.py", os.environ.get("END", "low"), seed]
runpy.run_path("bench_box/mix_cell.py", run_name="__main__")
