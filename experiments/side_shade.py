"""Side shade as weald runs it (side_light swap) against rays (experiments/side_shade.yaml). From the root:
uv run python experiments/side_shade.py grow none|swap SEED OUT.npz   twelve-kind bench, stands' leaf by layer kept; env START END READ B
uv run python experiments/side_shade.py rays FILE.npz ...             floors by rays, by weald with the switch off and on
uv run python experiments/side_shade.py ground                        a wooded hectare in the open, a bare one in a wood"""
import json
import os
import runpy
import sys
import tempfile

import jax.numpy as jnp
import numpy as np
from gap_light import sky, sun

from weald.bench import common
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.run import runner as run_mod

R = np.random.default_rng(5)
DIFFUSE, W = 0.55, 30.0


def directions(n):
    out = []
    for (d, w), k in ((sky(200, 180), round(DIFFUSE * n)), (sun(54.0, 60, 96), n - round(DIFFUSE * n))):
        out.append(d[R.choice(len(d), k, p=w)])
    return R.permutation(np.concatenate(out))


def thin():
    """Leaf thinning that gives slanting rays weald's own floor under a closed wood of leaf area 5."""
    up, lo, hi = directions(400_000)[:, 2], 0.2, 1.0
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if np.exp(-mid * 2.5 / up).mean() > np.exp(-2.5) else (lo, mid)
    return lo


def spread(depth):
    z, out = np.arange(rates.N_LAYERS), []
    for h in z + 0.5:
        on = np.clip(np.minimum(z + 1, h) - np.maximum(z, h * (1 - depth)), 0, None)
        out.append(on / on.sum())
    return np.stack(out)


def rays(t, k, n=500_000):
    """Floor light by stand: t (ny, nx, layers) of a block of 30 m stands that repeats."""
    ny, nx, _ = t.shape
    p, d = R.uniform(0, 1, (n, 2)) * [ny * W, nx * W], directions(n)
    run, tau = d[:, :2] / d[:, 2:], np.zeros(n)
    for z in range(int(np.nonzero(t.sum((0, 1)))[0].max()) + 1):
        for s in (0, 1):
            q = p + run * (z + (s + R.uniform(size=(n, 1))) / 2)
            tau += t[(q[:, 0] // W).astype(int) % ny, (q[:, 1] // W).astype(int) % nx, z] / 2
    at = (p[:, 0] // W).astype(int) * nx + (p[:, 1] // W).astype(int)
    return (np.bincount(at, np.exp(-k * tau / d[:, 2]), ny * nx) / np.bincount(at, minlength=ny * nx)).reshape(ny, nx)


def by_weald(t, side, **kw):
    """The model's own floor for stands of leaf t, one a cell, edges wrapped."""
    n = t.shape[0]
    m = common.runner("individuals", SyntheticGround.landform("flat", n=n, cell_m=100.0), patch_m2=900.0, slots=256, seed_rain=0.0,
                      edges="wrapped", side_light=side, **kw).model
    c = next(i for i, k in enumerate(m.classes) if not k.treeless)
    frac = np.zeros((n, n, m.C))
    frac[..., c] = 1
    full = np.zeros((n, n, m.C, rates.N_LAYERS))
    full[..., c, :] = t
    return np.asarray(m._light({"frac": jnp.asarray(frac)}, jnp.asarray(full))[1])[..., c]


def against_rays(files):
    k = thin()
    for f in files:
        z = np.load(f)
        for y in sorted(int(x[4:]) for x in z.files if x.startswith("tau_")):
            t = z[f"tau_{y}"].reshape(4, 4, -1).astype(float)
            true = {d: rays(t @ spread(d), k) for d in (0.5, 0.33, 0.75)}
            row = {"file": os.path.basename(f), "year": y, "rays": round(float(true[0.5].mean()), 3)}
            for side in ("none", "swap"):
                g = by_weald(t, side)
                row[side] = {"mean": round(float(g.mean()), 3)} | {f"within .05, crowns {d}": round(float((np.abs(g - r) <= 0.05).mean()), 3) for d, r in true.items()}
                row[side]["worst"] = round(float((g - true[0.5]).flat[np.abs(g - true[0.5]).argmax()]), 3)
            print(json.dumps(row), flush=True)


def ground():
    """Hectares of ground that will always differ: rays through 90 m blocks, the swap with a hectare a cell."""
    k, leaf = thin(), np.zeros(rates.N_LAYERS)
    leaf[19] = 2.5
    for name, inner in (("wooded hectare in the open", 1), ("bare hectare in a wood", 0)):
        cells = np.full((9, 9), 1 - inner)
        cells[3:6, 3:6] = inner
        true = rays(cells[..., None] * (leaf @ spread(0.5)), k, 1_500_000)[3:6, 3:6].mean()
        wood = np.full((9, 9), 1 - inner)
        wood[4, 4] = inner
        t = np.zeros((9, 9, 2, rates.N_LAYERS))
        t[..., 0, :] = wood[..., None] * leaf
        share = np.stack([wood, 1 - wood], -1)
        near = lambda x: sum(jnp.roll(x.sum(-1), (a, b), (0, 1)) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b)[..., None]  # noqa: E731
        got = {g: round(float(rates.swap_light(jnp.asarray(t @ rates.LEAF_SPREAD), jnp.asarray(share), jnp.asarray([0.0, 1.0]), W, near, ground=g)[1][4, 4, 1 - inner]), 3) for g in (0.4, 1.0)}
        print(name, "rays", round(float(true), 3), "swap by weight", got)


def grow(side, seed, out):
    old, seen = common.runner, []

    def runner(*a, **kw):
        extra = {"side_light": side} | ({"side_b": float(os.environ["B"])} if "B" in os.environ else {})
        return old(*a, **kw | (extra if side != "none" else {}))

    run0 = run_mod.Runner.run

    def run(self, *a, **kw):
        q = run0(self, *a, **kw)
        seen.append((self, q[0]))
        return q

    common.runner, run_mod.Runner.run = runner, run
    if "GUSTS" not in os.environ:
        os.environ["GUSTS"] = os.path.join(tempfile.mkdtemp(), "calm.npz")
        np.savez(os.environ["GUSTS"], g50_9=30.0, **{f"gust_9_{seed}": np.zeros(30)})
    os.environ.setdefault("READ", "20,50,100")
    sys.argv = ["mix_cell", os.environ.get("END", "low"), seed]
    runpy.run_path("bench_box/mix_cell.py", run_name="__main__")
    keep = {}
    for (r, st), y in zip(seen, os.environ["READ"].split(",")):
        m = r.model
        h, n, pe, _ = m._elements(st, m.live(r.params))
        keep |= {f"tau_{y}": np.asarray(m._tau(st, h, n, pe, m.stand_area(st["frac"]))), f"top_{y}": np.asarray(m._canopy(h, n)[0])}
    np.savez_compressed(out, **keep)


if __name__ == "__main__":
    what, args = sys.argv[1], sys.argv[2:]
    {"grow": grow, "rays": lambda *f: against_rays(f), "ground": ground}[what](*args)
