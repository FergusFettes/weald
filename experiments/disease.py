"""Elm disease and ash dieback in a mixed wood, on and off (#7). Building: made-up weather, no counts of a real wood read.

The wood is bench_box/mix_cell.py's: 16 cells of a hectare with wrapped edges, one 900 m2 stand each, every cell started with one kind.
PLACES: hillfoot is mix_cell's own, 7.0 C and 1,800 mm under wold's Rannoch gusts with the native kinds of Scotland; lowland is
9.5 C and 750 mm with beech and lime added and the same gusts at 0.87, so that the 50-year gust is 36 m/s.
START bare: patches of young trees, the diseases there from year 0. today: the same wood grown 150 years without them, then on.

uv run python experiments/disease.py run OUT.jsonl workers [place;...] [arm;...]   (env GUSTS, npz: g50_9, gust_9_<seed>)
uv run python experiments/disease.py tell OUT.jsonl"""
import json
import multiprocessing
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SCOTS = ["pine", "birch", "rowan", "aspen", "willow", "alder", "oak", "hazel", "juniper", "holly", "ash", "elm"]
PLACES = {"hillfoot": (dict(t_mean=7.0, t_amp=5.8, precip=1800.0), SCOTS, 1.0),
          "lowland": (dict(t_mean=9.5, t_amp=6.2, precip=750.0), SCOTS + ["beech", "lime"], 0.87)}
ELM, ASH = ("elm_disease",), ("ash_dieback",)
ARMS = {"off": (None, (), {}), "low": ("low", ELM + ASH, {}), "high": ("high", ELM + ASH, {}),
        "elm low": ("low", ELM, {}), "elm high": ("high", ELM, {}), "ash low": ("low", ASH, {}), "ash high": ("high", ASH, {}),
        "high, elm 15 %": ("high", ELM + ASH, {"ELM_DISEASE": {"low": 0.007, "high": 0.15}}),  # all southern England, 1971 to 1978
        "high, elm from 20 cm": ("high", ELM + ASH, {"ELM_DISEASE_D": 20.0}),
        "high, no ash spared": ("high", ELM + ASH, {"ASH_TOLERANT": {"low": 0.4, "high": 0.0}})}
READ = {"bare": (100, 200, 300), "today": (0, 10, 30, 50, 100, 150)}
GROWN, M, SEEDS = 150, 4, (1, 2, 3)


def ground(place, seed):
    from weald.ground.synthetic import SyntheticGround
    site, kinds, wind = PLACES[place]
    g = SyntheticGround.sites([site] * M, patches=M, cell_m=100.0)
    z = np.load(os.environ["GUSTS"])
    g50, gusts = float(z["g50_9"]) * wind, z[f"gust_9_{seed}"] * wind

    def forcing(years, read=g.forcing):
        f, yy = dict(read(years)), np.asarray(list(years))
        for k, v in f.items():
            if np.ndim(v) >= 4 and np.shape(v)[3] == len(g.classes):
                f[k] = np.ascontiguousarray(np.asarray(v)[:, :, :, [1]])  # the dry class whole, as mix_cell
        sh = np.shape(f["t_cold"])
        f["site_fraction"] = np.ones(sh + (1,))
        return f | {"gust": np.broadcast_to(gusts[yy % len(gusts)][:, None, None, None], sh + (1,)).copy(), "gust_50": np.full(sh + (1,), g50)}
    return type("G", (), {"pet_form": g.pet_form, "grid": g.grid, "classes": (g.classes[1],), "static": g.static,
                          "forcing": staticmethod(forcing), "accept": staticmethod(lambda *a: None)})(), kinds


def make(place, seed, end, arm):
    from weald.bench.common import runner
    from weald.processes import rates
    from weald.run.boxes import BOXES
    from weald.taxa.library import load
    disease, deaths, constants = ARMS[arm]
    for k, v in constants.items():
        setattr(rates, k, v)
    g, kinds = ground(place, seed)
    cfg = {k: v for k, v in BOXES.items() if not k.startswith(("seedling_", "exposure_", "esc_"))}  # mix_cell's rules, older than those three
    cfg |= dict(mortality=(*BOXES["mortality"], *deaths), disease=disease, drought_slopes=g.pet_form, light_even=True, young_end=end,
                edges="wrapped", seed_rain=0.0, climate="fixed", wet_rule="limits", leaf_stem="off") | rates.old_oak(end, kinds)  # oak and birch's leaf as the stored runs had it
    return runner("individuals", g, lib=load("british15").subset(kinds), **cfg), kinds


def sow(r, kinds, seed):
    import jax.numpy as jnp

    from weald.processes import rates
    names, st = list(r.lib.names), r.init_state(0)
    pe = {k: np.asarray(v) for k, v in r.model.live(r.params).items()}
    cell = [kinds[i % len(kinds)] for i in np.random.default_rng(7).permutation(M * M)]
    for k in kinds:
        q = {a: jnp.asarray(b[names.index(k)]) for a, b in pe.items()}
        h = float(min(18.0, 0.8 * float(q["h_max"])))
        want = np.zeros(st["frac"].shape)
        want.reshape(M * M, -1)[[i for i, c in enumerate(cell) if c == k]] = 0.1 * 900.0 / float(rates.crown_area(jnp.asarray(h), q))
        st, _ = r.plant(st, k, want * (np.asarray(st["frac"]) > 0), h, seed=seed, year=0)
    return st


def look(r, st):
    """By kind, a hectare over the 16: stems from 1.3 m, stems from 10 cm, trunk area m2, crown m2; and the thickest trunk, cm."""
    import jax.numpy as jnp

    from weald.processes import rates
    m = r.model
    h, n, q, _ = m._elements(st, m.live(r.params))
    d, h = np.asarray(rates.stem_dbh(h, q)), np.asarray(h)
    n = np.broadcast_to(np.asarray(n), h.shape) * np.asarray(m.speaks(st["frac"]))[..., None] * (h >= 1.3)
    ca, tx = n * np.asarray(rates.crown_area(jnp.asarray(h), q)), np.asarray(st["tx"])
    out = {}
    for j, k in enumerate(r.lib.names):
        w = n * (tx == j)
        out[k] = [round(float(x), 3) for x in (w.sum() / M ** 2, (w * (d >= 10)).sum() / M ** 2, (w * np.pi * (d / 200) ** 2).sum() / M ** 2,
                                               (ca * (tx == j)).sum() / M ** 2, np.where(w > 0, d, 0).max())]
    return out


def job(a):
    place, end, seed, start, arm = a
    t0, rows = time.time(), {}
    r, kinds = make(place, seed, end, arm)
    if start == "today":
        off, _ = make(place, seed, end, "off")
        st = off.run(range(GROWN), state=sow(off, kinds, seed), seed=seed)[0]
        if "ash_dieback" in r.cfg.mortality:
            st = r.model.draw_tolerance(st, r.gcell, seed, GROWN)
        first = yr = GROWN
    else:
        st, first, yr = sow(r, kinds, seed), 0, 0
    for at in READ[start]:
        if first + at > yr:
            st = r.run(range(yr, first + at), state=st, seed=seed)[0]
            yr = first + at
        rows[at] = look(r, st)
    return dict(place=place, end=end, seed=seed, start=start, arm=arm, at=rows, seconds=round(time.time() - t0))


def pin(count):
    with count.get_lock():
        i, count.value = count.value, count.value + 1
    cores = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cores[2 * i % len(cores)], cores[(2 * i + 1) % len(cores)]})


def run(out, workers, places=PLACES, arms=ARMS):
    jobs = [(p, e, s, st, a) for s in SEEDS for p in places for e in ("low", "high") for st in READ for a in arms]
    ctx = multiprocessing.get_context("spawn")
    # a fresh process for each job, for an arm's constants are set in the module
    with ProcessPoolExecutor(workers, mp_context=ctx, initializer=pin, initargs=(ctx.Value("i", 0),), max_tasks_per_child=1) as ex, open(out, "w") as f:
        for x in ex.map(job, jobs):
            f.write(json.dumps(x) + "\n")
            f.flush()


def tell(path):
    """Mean over seeds and, in brackets, least and most: shares of crown cover, and the whole wood against 'off' seed by seed."""
    by = defaultdict(dict)
    for x in map(json.loads, open(path)):
        for at, k in x["at"].items():
            by[x["place"], x["end"], x["start"], int(at), x["arm"]][x["seed"]] = k

    def f(v, p=0):
        return f"{np.mean(v):.{p}f} [{min(v):.{p}f}, {max(v):.{p}f}]"
    for key in sorted(by, key=lambda k: (k[:4], list(ARMS).index(k[4]))):
        base, rows = by[(*key[:4], "off")], by[key]
        tot = {s: np.sum([v[:4] for v in k.values()], 0) for s, k in rows.items()}
        t0 = {s: np.sum([v[:4] for v in k.values()], 0) for s, k in base.items()}
        share = {k: [100 * rows[s][k][3] / tot[s][3] for s in rows] for k in next(iter(rows.values()))}
        lead = sorted(share, key=lambda k: -np.mean(share[k]))[:5]
        print(*key, "| ash", f(share["ash"]), "elm", f(share["elm"]), "|", ", ".join(f"{k} {np.mean(share[k]):.0f}" for k in lead),
              "| trunk", f([tot[s][2] for s in rows], 1), "change", f([tot[s][2] - t0[s][2] for s in rows], 1),
              "| stems", f([tot[s][0] for s in rows]), "from 10 cm", f([tot[s][1] for s in rows]),
              "| ash trunk", f([rows[s]["ash"][2] for s in rows], 1), "elm", f([rows[s]["elm"][2] for s in rows], 1),
              "| thickest elm", f([rows[s]["elm"][4] for s in rows]))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], int(sys.argv[3]), *[tuple(a.split(";")) for a in sys.argv[4:]])
    else:
        tell(sys.argv[2])
