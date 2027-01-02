"""Building, #4. Does measured height growth by water depth, in place of a guess, bring seedlings nearer other trials, and what
does it do to a wood on bog? See wet_seedlings.yaml.

uv run python experiments/wet_seedlings.py pace                       yearly height growth by depth, beside Saarinen 2013
uv run python experiments/wet_seedlings.py map OUT.jsonl workers      highland_pine's bog wood at seven depths (env GUSTS; CM, YOUNG for others)
uv run python experiments/wet_seedlings.py tell OUT.jsonl             its table"""
import json
import os
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

import numpy as np

# Saarinen et al. 2013 (Suo 64: 51-75), sown pine on scalped peat, two trials. (median depth cm, height growth cm) at the wet end
# of the line drawn for each class of highest July-August water, read off the figures by eye, about 1 cm either way.
SAARINEN = {
    "trial 1, fig. 7B, fifth year": [(10.5, 4.2), (16.4, 7.9), (16.4, 12.1), (22, 15.4), (25.3, 17.9), (29, 20.3)],
    "trial 2, fig. 8B, third year, bare peat": [(17, 1.9), (24, 6.2), (27, 7.6), (30, 9.5), (43, 11.3)],
}
RULES = {"guess": {}, "trees": {"wet_slope_guess": None, "wet_slope_guess_fed": None}, "hard": {"seedling_wet": "hard"}, "kind": {"seedling_wet": "kind"}}
MAP_CM = [int(x) for x in os.environ.get("CM", "3,7,12,18,25,35,45").split(",")]
ARMS = ["whole+bog" + x for x in os.environ.get("YOUNG", ",+leaders,+birchtrial").split(",")]


def growth(rule, depths_m, i):
    """cm a year of pine and of birch in height class i, open ground, no bites, by constant depth; Derry's climate and wet class."""
    import jax.numpy as jnp

    from weald.bench.common import make, recipe, taxa
    from weald.ground.synthetic import SyntheticGround
    from weald.processes import rates
    from weald.run.boxes import REP, boxes

    n = len(depths_m)
    g = SyntheticGround.sites([dict(t_mean=5.5, t_amp=6.5, precip=1100., wetness=1.)] * n, cell_m=25.)
    cfg, _ = boxes(young_end="low", seedling_end="hill", bog="thin", drought_slopes=g.pet_form,
                   changes=dict(leaf_crown=(), drought_keep=(), patch_m2=625., slots=160, leaf_stem="off") | RULES[rule], edges="wrapped", light_even=True, seed_rain=0.)
    r = make(recipe(REP), g, lib=taxa(["pine", "birch"]), **cfg)
    m, p = r.model, r.model.live(r.params)
    f = {k: jnp.asarray(v[0]) for k, v in g.forcing(range(1)).items()}
    f |= {"dams": jnp.full(g.grid.shape, 16.), "gyc_share": jnp.full(g.grid.shape, 0.8),
          "water_depth": jnp.broadcast_to(jnp.asarray(depths_m)[:, None, None, None], f["site_fraction"].shape + (12,))}
    st = r.init_state(0)
    floor, drv = m._rates(st, f, p)[4:6]
    out, after = m._seedlings(st | {"sdl": st["sdl"].at[..., i].set(1.)}, jnp.zeros_like(drv["est_ok"]), floor, drv, f, p)
    assert not np.any(out)
    edges = np.array(rates.SEEDLING_EDGES[:-1])
    cm = 100 * (np.asarray(after["sdl"]) @ (edges - edges[i]))
    return {k: cm[:, 0, 2, j] for j, k in enumerate(r.lib.names)}


def pace():
    for i in (1, 3):
        for rule in RULES:
            for k, v in growth(rule, [0.07, 0.117, 0.2, 0.35, 0.43, 0.5], i).items():
                print(f"class {i} {rule:6s} {k:5s} cm/yr at 7, 11.7, 20, 35, 43, 50 cm", v.round(2).tolist())
    for trial, rows in SAARINEN.items():
        d, y = np.array(rows).T
        seen = y / y.max()
        print(trial, "depths", d.tolist(), "measured share of best", seen.round(2).tolist())
        for rule in ("guess", "trees", "hard"):
            v = growth(rule, d / 100, 3)["pine"]
            share = v / v.max()  # best within the trial, as the measured
            print(f"  {rule:6s} {share.round(2).tolist()} rms error {np.sqrt(((share - seen) ** 2).mean()):.2f}")


def every(out, workers):
    cores, jobs = Queue(), [(d, a, e, s) for d in MAP_CM for s in "123" for a in ARMS for e in ("low", "high")]
    for i in range(workers):
        cores.put(f"{2 * i},{2 * i + 1}")

    def go(job):
        d, *args = job
        c = cores.get()
        try:
            return job, subprocess.run(["taskset", "-c", c, sys.executable, "experiments/highland_pine.py", "one", *args],
                                       capture_output=True, text=True, env=dict(os.environ, DEPTH=str(d / 100)))
        finally:
            cores.put(c)

    with ThreadPoolExecutor(workers) as ex, open(out, "w") as f:
        for job, o in ex.map(go, jobs):
            rows = [x for x in o.stdout.splitlines() if x.startswith("{")]
            if o.returncode or not rows:
                print("FAILED", job, o.stderr[-600:], flush=True)
            for x in rows:
                f.write(x + "\n")
                f.flush()


def tell(out):
    runs = defaultdict(dict)
    for x in map(json.loads, open(out)):
        runs[x["end"], round(100 * x["depth_m"]), x["arm"]][x["seed"]] = x["at"]
    for t in ("100", "400"):
        print(f"\nyear {t}. count, depth cm, arm: pine % of trunk area by seed; less the guess, by seed; stems/ha from 5 cm; trunk m2/ha pine, birch; most slots")
        for (e, d, a), by in sorted(runs.items()):
            share = {s: 100 * r[t]["ba"]["pine"] / max(sum(r[t]["ba"].values()), 1e-9) for s, r in by.items()}
            base = runs[e, d, ARMS[0]]
            less = [round(share[s] - 100 * base[s][t]["ba"]["pine"] / max(sum(base[s][t]["ba"].values()), 1e-9), 1) for s in sorted(share)]
            stems = np.mean([sum(r[t]["young"].values()) + sum(r[t]["big"].values()) for r in by.values()])
            ba = [np.mean([r[t]["ba"][k] for r in by.values()]) for k in ("pine", "birch")]
            slots = max(r[y]["slots"] for r in by.values() for y in r)
            print(f"  {e:4s} {d:2d} {a[9:] or '+guess':12s} {[round(share[s], 1) for s in sorted(share)]} {less} {stems:.0f} {ba[0]:.1f} {ba[1]:.1f} {slots}")


if __name__ == "__main__":
    if sys.argv[1] == "pace":
        pace()
    elif sys.argv[1] == "map":
        every(sys.argv[2], int(sys.argv[3]))
    else:
        tell(Path(sys.argv[2]))
