"""Elm root suckering after Dutch elm disease on mixed stands (#114). Building: made-up weather, no counts of a real wood read.

Uses experiments/disease.py's 16-cell hillfoot and lowland mixed woods (seeds 1, 2, 3 paired), comparing disease="high"
without suckering against resprout="stump" across elm sucker rates (0.5, 1.0, 2.0, 3.0 shoots/stem), a 56 cm upper
sprouting cap, a 20 cm attack size, and all-species sprouting with and without elm.

uv run python experiments/elm_suckers.py run OUT.jsonl workers [place;...] [arm;...]   (env GUSTS)
uv run python experiments/elm_suckers.py tell OUT.jsonl"""
import json
import multiprocessing
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import disease as D

# arm -> (resprout, sprout_taxa, sprout_rates, rate_overrides)
ARMS = {
    "off": ("none", (), (), {}),
    "elm_0.5": ("stump", ("elm",), (("elm", 0.5),), {}),
    "elm_1.0": ("stump", ("elm",), (), {}),
    "elm_2.0": ("stump", ("elm",), (("elm", 2.0),), {}),
    "elm_3.0": ("stump", ("elm",), (("elm", 3.0),), {}),
    "elm_1.0_cap56": ("stump", ("elm",), (), {"elm_max_age": 30}),
    "off_d20": ("none", (), (), {"ELM_DISEASE_D": 20.0}),
    "elm_1.0_d20": ("stump", ("elm",), (), {"ELM_DISEASE_D": 20.0}),
    "all_no_elm": ("stump", (), (("elm", 0.0),), {}),
    "all_with_elm": ("stump", (), (), {}),
}
PAIRS = {
    "elm_0.5": "off",
    "elm_1.0": "off",
    "elm_2.0": "off",
    "elm_3.0": "off",
    "elm_1.0_cap56": "off",
    "elm_1.0_d20": "off_d20",
    "all_with_elm": "all_no_elm",
}
READ = {"bare": (50, 100, 150, 200, 300), "today": (0, 10, 30, 50, 100, 150)}


def make(place, seed, end, arm):
    from weald.bench.common import runner
    from weald.processes import rates
    from weald.run.boxes import BOXES
    from weald.taxa.library import load

    resprout, sprout_taxa, sprout_rates, overrides = ARMS[arm]
    for k, v in overrides.items():
        if k == "elm_max_age":
            p, a0, _ = rates.SPROUT_STUMPS["elm"]
            rates.SPROUT_STUMPS["elm"] = (p, a0, v)
        else:
            setattr(rates, k, v)
    g, kinds = D.ground(place, seed)
    cfg = {k: v for k, v in BOXES.items() if not k.startswith(("seedling_", "exposure_", "esc_"))}
    cfg |= dict(
        mortality=(*BOXES["mortality"], *D.ELM, *D.ASH),
        disease="high",
        drought_slopes=g.pet_form,
        light_even=True,
        young_end=end,
        edges="wrapped",
        seed_rain=0.0,
        climate="fixed",
        wet_rule="limits",
        resprout=resprout,
        sprout_taxa=sprout_taxa,
        sprout_rates=sprout_rates,
        leaf_stem="off",
    ) | rates.old_oak(end, kinds)  # oak and birch's leaf as the stored runs had it
    return runner("individuals", g, lib=load("british15").subset(kinds), **cfg), kinds


def look(r, st):
    """Per kind, per hectare over 16 ha: stems >=1.3 m, stems >=10 cm, stems >=20 cm, trunk m2, crown m2, thickest cm; plus max slots."""
    import jax.numpy as jnp

    from weald.processes import rates

    m = r.model
    h, n, q, _ = m._elements(st, m.live(r.params))
    d, h = np.asarray(rates.stem_dbh(h, q)), np.asarray(h)
    occ = (np.asarray(n) > 0).sum(-1)
    n = np.broadcast_to(np.asarray(n), h.shape) * np.asarray(m.speaks(st["frac"]))[..., None] * (h >= 1.3)
    ca, tx = n * np.asarray(rates.crown_area(jnp.asarray(h), q)), np.asarray(st["tx"])
    out = {}
    for j, k in enumerate(r.lib.names):
        w = n * (tx == j)
        out[k] = [
            round(float(x), 3)
            for x in (
                w.sum() / D.M**2,
                (w * (d >= 10)).sum() / D.M**2,
                (w * (d >= 20)).sum() / D.M**2,
                (w * np.pi * (d / 200) ** 2).sum() / D.M**2,
                (ca * (tx == j)).sum() / D.M**2,
                np.where(w > 0, d, 0).max(),
            )
        ]
    return {"taxa": out, "max_slots": int(occ.max())}


def job_bare(a):
    place, end, seed, arm = a
    t0, rows = time.time(), {}
    r, kinds = make(place, seed, end, arm)
    st, yr = D.sow(r, kinds, seed), 0
    for at in READ["bare"]:
        if at > yr:
            st = r.run(range(yr, at), state=st, seed=seed)[0]
            yr = at
        rows[at] = look(r, st)
    return [dict(place=place, end=end, seed=seed, start="bare", arm=arm, at=rows, seconds=round(time.time() - t0, 1))]


def job_today_group(a):
    """Grow the 150-year pre-disease stand once per (place, end, seed), then branch all requested arms."""
    place, end, seed, arms = a
    from weald.processes import rates

    orig_stumps = dict(rates.SPROUT_STUMPS)
    orig_d = rates.ELM_DISEASE_D
    off, kinds = D.make(place, seed, end, "off")
    st0 = off.run(range(D.GROWN), state=D.sow(off, kinds, seed), seed=seed)[0]
    out = []
    for arm in arms:
        rates.SPROUT_STUMPS.clear()
        rates.SPROUT_STUMPS.update(orig_stumps)
        rates.ELM_DISEASE_D = orig_d
        t0, rows = time.time(), {}
        r, _ = make(place, seed, end, arm)
        st = r.model.draw_tolerance(st0, r.gcell, seed, D.GROWN)
        yr = D.GROWN
        for at in READ["today"]:
            if D.GROWN + at > yr:
                st = r.run(range(yr, D.GROWN + at), state=st, seed=seed)[0]
                yr = D.GROWN + at
            rows[at] = look(r, st)
        out.append(dict(place=place, end=end, seed=seed, start="today", arm=arm, at=rows, seconds=round(time.time() - t0, 1)))
    return out


def run(out, workers, places=tuple(D.PLACES), arms=tuple(ARMS)):
    bare_jobs = [(p, e, s, a) for s in D.SEEDS for p in places for e in ("low", "high") for a in arms]
    today_jobs = [(p, e, s, arms) for s in D.SEEDS for p in places for e in ("low", "high")]
    ctx = multiprocessing.get_context("spawn")
    with open(out, "w") as f:
        with ProcessPoolExecutor(workers, mp_context=ctx, initializer=D.pin, initargs=(ctx.Value("i", 0),), max_tasks_per_child=1) as ex:
            for res in ex.map(job_bare, bare_jobs):
                for x in res:
                    f.write(json.dumps(x) + "\n")
                f.flush()
            for res in ex.map(job_today_group, today_jobs):
                for x in res:
                    f.write(json.dumps(x) + "\n")
                f.flush()


def tell(path):
    by = defaultdict(dict)
    max_slots = 0
    for x in map(json.loads, open(path)):
        for at, snap in x["at"].items():
            max_slots = max(max_slots, snap["max_slots"])
            by[x["place"], x["end"], x["start"], int(at), x["arm"]][x["seed"]] = snap["taxa"]

    def f(v, p=1):
        return f"{np.mean(v):.{p}f} [{min(v):.{p}f}, {max(v):.{p}f}]"

    print(f"Peak occupied slots at sampled years across all runs: {max_slots} / 1536")
    for key in sorted(by, key=lambda k: (k[:4], list(ARMS).index(k[4]))):
        place, end, start, at, arm = key
        rows = by[key]
        seeds = sorted(rows)
        tot = {s: np.sum([v[:5] for v in rows[s].values()], 0) for s in seeds}
        share = {k: [100 * rows[s][k][4] / tot[s][4] for s in seeds] for k in rows[seeds[0]]}
        lead = sorted(share, key=lambda k: -np.mean(share[k]))[:4]
        delta = ""
        if arm in PAIRS and (*key[:4], PAIRS[arm]) in by:
            base = by[(*key[:4], PAIRS[arm])]
            t0 = {s: np.sum([v[:5] for v in base[s].values()], 0) for s in seeds}
            de = [100 * rows[s]["elm"][4] / tot[s][4] - 100 * base[s]["elm"][4] / t0[s][4] for s in seeds]
            dba = [tot[s][3] - t0[s][3] for s in seeds]
            delta = f" | d_elm {f(de, 1)} d_ba {f(dba, 1)}"
        print(
            f"{place:8s} {end:4s} {start:5s} y{at:3d} {arm:14s}"
            f" | elm {f(share['elm'], 1)}% (stems {f([rows[s]['elm'][0] for s in seeds], 0)}"
            f", >=10 {f([rows[s]['elm'][1] for s in seeds], 0)}, >=20 {f([rows[s]['elm'][2] for s in seeds], 0)}"
            f", ba {f([rows[s]['elm'][3] for s in seeds], 2)}, dmax {f([rows[s]['elm'][5] for s in seeds], 1)})"
            f" | tot_stems {f([tot[s][0] for s in seeds], 0)} tot_ba {f([tot[s][3] for s in seeds], 1)}"
            f" | " + ", ".join(f"{k} {np.mean(share[k]):.0f}" for k in lead) + delta
        )


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], int(sys.argv[3]), *[tuple(a.split(";")) for a in sys.argv[4:]])
    else:
        tell(sys.argv[2])
