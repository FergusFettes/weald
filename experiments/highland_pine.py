"""Building. Which part of the set-up hands Highland ground to pine (issue 2)? The 16 ha test wood of bench_box/mix_cell.py, where kinds stay
mixed, is turned one part at a time into the Highland set-up under the 'boxes' preset, and back. See highland_pine.yaml.

uv run python experiments/highland_pine.py one ARM young_end seed          one run, a JSON line; env READ=100,200,300,400
uv run python experiments/highland_pine.py all OUT.jsonl workers [arms]    every arm, both ends, seeds 1-3, two cores a run
uv run python experiments/highland_pine.py tell OUT.jsonl                  the tables
env GUSTS=<npz, keys g50_9, gust_9_<seed>>: wold's Rannoch gusts

"wide" is the whole on 16 km2 (16 x 16 cells of 250 m), pine and birch each a closed wood of 1 km2, rowan one cell, the rest bare.
On bog, sapcurve uses the depth curves for growth up to 1.3 m, treecurve for growth thereafter.
A plus sign adds a part to the wood ("wood+hill"), a minus sign takes one from the whole ("whole-hill")."""
import json
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from queue import Queue

import numpy as np

KINDS = ["pine", "birch", "rowan", "aspen", "willow", "alder", "oak", "hazel", "juniper", "holly", "ash", "elm"]  # as mix_cell
# hill, lowland: the seedling stage with that end; limits: ESC warmth and wind and the exposure height;
# seeds: only pine, birch and a little rowan stand near; grown: what stands near starts as closed wood, not as clumps of a tenth cover
WHOLE = ("hill", "limits", "seeds", "grown")
# parts tried on either side but not in the whole: cold (5.2 C, 2,200 mm), bog (wet class, thin), and pine with one trait of birch's
OTHER = ("lowland", "cold", "bog", "life", "stout", "height", "shade")
START = ("fair", "pure")  # on the whole only
WIDE = ("mixed", "pure", "reach", "lowland", "height", "stout")
ARMS = ["wood", *(f"wood+{p}" for p in WHOLE + OTHER), "whole", *(f"whole-{p}" for p in WHOLE), *(f"whole+{p}" for p in OTHER), *(f"whole+{p}" for p in START), "wide", *(f"wide+{p}" for p in WIDE), "whole+cold+bog", "whole+cold+pure", "whole+cold+windy", "whole+cold-limits", "whole+berry", "whole+cold+berry", "whole+cold+berry+plain"]  # signs may be strung together
# mixed: the wide start's woods scattered cell by cell, not in blocks; fair: birch as many cells as pine; pure: birch one cell, pine the rest (5 of 16, or 16 of 256);
# reach: pine's seed goes as far as birch's; stout: birch's d_max, which sets background deaths by thickness; life: max_age, for the record;
# windy: DAMS 18, not 16; berry: rowan scattered through four cells, not one;
# plain: rowan with birch's shade traits, all six; also in ARMS on whole+cold+berry: priors, sourced and the single ones: only those of ROWAN's line
TRAITS = {"life": ("max_age",), "stout": ("d_max",), "reach": ("disp_m",), "height": ("h_max",), "shade": ("shade_tol", "kly94", "kla94", "lc", "shade_score", "kligha")}
ROWAN = {"plain": TRAITS["shade"], "priors": ("shade_tol", "lc"), "sourced": ("kly94", "kla94", "shade_score", "kligha"),
         "tol": ("shade_tol",), "lc": ("lc",), "score": ("shade_score",), "kla": ("kla94",), "kly": ("kly94",)}
ARMS.extend(f"whole+cold+berry+{p}" for p in ROWAN if p != "plain")
GALES = ("calm", "leafless", "winter")  # calm: no gales; leafless: kinds bare in winter meet half the wind's moment, Lai 1955's least (leaves raise crown drag two- to tenfold)
EVERGREEN = ("pine", "juniper", "holly")
NEAR = {"pine": 4, "birch": 2, "rowan": 1}  # cells of 16 that hold each at the start under "seeds"; a guess, the other nine bare


# Synthetic priors in metres. Keep April–September and May–October
# means at 5 cm by offsetting July and August against May, June and September.
# April and October must agree, so move both with the other shoulder months.
SUMMER = {"wetjul": (0.07, 0.01), "dryjul": (0.03, 0.09)}
YOUNG = {"sown": "sown", "sown_pine": "sown_pine", "birchonly": "birch", "pineleaders": "pine", "leaders": "hard", "birchtrial": "kind", "birchpaired": "paired"}  # seedling_wet, measured growth by depth (wet_seedlings.yaml)
BOG_GUESSES = {"wg01": 0.1, "wg03": 0.3}  # highland_peat.yaml: pre- and post-#131 presets
LEAF = {"birchleaf": "forrester2017_birch", "oldleaf": "off"}  # birch_leaf.yaml: birch on its measured leaf, or on ForClim's
ENTRY = {"planted": "planted", "mean": "hard_mean", "shared": "hard_shared"}


def parts(arm):
    base, *signed = re.split(r"(?=[+-])", arm)
    known = {*WHOLE, *OTHER, *START, *WIDE, *ROWAN, "windy", "berry", "quickbirch", *GALES, *SUMMER, *ENTRY, "sapcurve", "treecurve", *YOUNG, "peat", "unhalved", *BOG_GUESSES, *LEAF}
    if bad := [p for p in signed if p[1:] not in known]:
        raise ValueError(f"{arm}: no part called {bad}")
    on = set({"wood": (), "whole": WHOLE, "wide": (*WHOLE, "wide")}[base])
    for p in signed:
        on = on - {p[1:]} if p[0] == "-" else on | {p[1:]}
        if p == "+lowland":
            on -= {"hill"}
    if "quickbirch" in on and ("hill" not in on or "lowland" in on):
        raise ValueError("quickbirch needs hill seedlings")
    if len(on.intersection(GALES)) > 1:
        raise ValueError("choose one gale rule")
    if len(on.intersection(SUMMER)) > 1 or len(on.intersection(ENTRY)) > 1:
        raise ValueError("choose one summer and one entry rule")
    if on & {"sapcurve", *YOUNG} and len(on & {"sapcurve", *YOUNG}) > 1:
        raise ValueError("choose one seedling water rule")
    if on & {"sapcurve", "treecurve", *YOUNG, *SUMMER, *ENTRY, "peat", "unhalved", *BOG_GUESSES} and "bog" not in on:
        raise ValueError("depth curves need bog")
    if "unhalved" in on and "peat" not in on:
        raise ValueError("unhalved needs peat")
    if len(on & {"treecurve", *BOG_GUESSES}) > 1:
        raise ValueError("choose one bog growth guess")
    if "sapcurve" in on and not on & {"hill", "lowland"}:
        raise ValueError("sapcurve needs the seedling stage")
    return on


def split_wet_growth(m, sapcurve):
    """Use the other depth response only while growing to 1.3 m."""
    from copy import copy
    from dataclasses import replace

    from weald.run.boxes import BOG

    young = copy(m)
    young.cfg = replace(m.cfg, **{k: None if sapcurve else BOG["thin"][k] for k in ("wet_slope_guess", "wet_slope_guess_fed")})
    slope, seedlings = m._wet_slope, m._seedlings

    def both(*args):
        return slope(*args) | {"seedling_wet": young._wet_slope(*args)["f_wet"]}

    def grow(state, exp_n, floor, drv, f, p):
        return seedlings(state, exp_n, floor, drv | {"f_wet": drv["seedling_wet"]}, f, p)

    m._wet_slope, m._seedlings = both, grow


def one(arm, end, seed, *, audit=None, sources=None):
    import jax.numpy as jnp

    from weald.bench.common import make, recipe
    from weald.core.model import RAW
    from weald.ground.synthetic import SyntheticGround
    from weald.processes import rates
    from weald.run.boxes import REP, boxes
    from weald.taxa.library import load

    on, t0 = parts(arm), time.time()
    M, cell = (16, 250.0) if "wide" in on else (4, 100.0)
    read = [int(x) for x in os.environ.get("READ", "100,200,300,400").split(",")]
    site = {"t_mean": 5.2, "t_amp": 5.8, "precip": 2200.0} if "cold" in on else {"t_mean": 7.0, "t_amp": 5.8, "precip": 1800.0}
    if "bog" in on:
        site |= {"wetness": 1.0, "soil_depth": 0.5}
    g = SyntheticGround.sites([site] * M, patches=M, cell_m=cell)
    cls = 2 if "bog" in on else 1
    z = np.load(os.environ["GUSTS"])
    g50, gusts = float(z["g50_9"]), z[f"gust_9_{seed}"]

    depth = np.full(12, float(os.environ.get("DEPTH", 0.05)))  # prior, constant bog control
    for key in on.intersection(SUMMER):
        shoulder, summer = SUMMER[key]
        depth[3:10] = shoulder
        depth[6:8] = summer

    def forcing(years):
        f = dict(g.forcing(years))
        f = {k: np.ascontiguousarray(np.asarray(v)[:, :, :, [cls]]) if np.ndim(v) >= 4 and np.shape(v)[3] == len(g.classes) else v for k, v in f.items()}
        sh = np.shape(f["t_cold"])
        gust = gusts[np.asarray(list(years)) % len(gusts)][:, None, None, None]
        # DAMS and share of height: rannoch_ba.py's guess for an open hill. Unread unless "limits" is on
        return f | {"site_fraction": np.ones(sh + (1,)), "gust": np.broadcast_to(gust, sh + (1,)).copy(), "gust_50": np.full(sh + (1,), g50),
                    "dams": np.full(sh, 18.0 if "windy" in on else 16.0), "gyc_share": np.full(sh, 0.8)} | ({"water_depth": np.broadcast_to(depth, sh + (1, 12)).copy()} if "bog" in on else {}) | ({"base_status": np.full(sh + (1,), 0.1)} if "peat" in on else {})

    ground = type("G", (), {"pet_form": g.pet_form, "grid": g.grid, "classes": (g.classes[cls],), "static": g.static,
                            "forcing": staticmethod(forcing), "accept": staticmethod(lambda *a: None)})()
    lib = load("british15").subset(KINDS)
    lib.taxa = {k: dict(v) for k, v in lib.taxa.items()}
    for p in on & set(TRAITS):
        for t in TRAITS[p]:
            lib.taxa["pine"][t] = dict(lib.taxa["pine"][t], value=lib.taxa["birch"][t]["value"])
    for p in on & set(ROWAN):
        for t in ROWAN[p]:
            lib.taxa["rowan"][t] = dict(lib.taxa["rowan"][t], value=lib.taxa["birch"][t]["value"])
    limits, stage = "limits" in on, bool(on & {"hill", "lowland"})
    changes = {"exposure_height": limits, "esc_climate": limits, "seedling_stage": stage}
    if "SLOTS" in os.environ:
        changes["slots"] = int(os.environ["SLOTS"])
    if "treecurve" in on:
        changes |= {"wet_slope_guess": None, "wet_slope_guess_fed": None}
    for key in on.intersection(BOG_GUESSES):
        changes |= {"wet_slope_guess": BOG_GUESSES[key], "wet_slope_guess_fed": BOG_GUESSES[key]}  # its ground is very poor under "peat" alone
    if "unhalved" in on:
        changes["poor_peat_entry"] = (("birch", 1.0),)
    if "winter" in on:
        changes["storm_rule"] = "gales_winter"
    for key in on.intersection(ENTRY):
        changes["wet_slope"] = ENTRY[key]
    for key in on.intersection(YOUNG):
        changes["seedling_wet"] = YOUNG[key]
    for key in on.intersection(LEAF):
        changes["leaf_stem"] = LEAF[key]
    if "calm" in on:
        changes |= {"disturbance": "none", "storm_spread": 0.0}
    if not stage:
        changes["seedling_pace"] = None
    changes |= rates.old_oak(end, lib.names)  # oak as the stored runs had it
    cfg, name = boxes(young_end=end, seedling_end="lowland" if "lowland" in on else "hill", bog="thin" if "bog" in on else "none", drought_slopes=g.pet_form,
                      changes=changes, edges="wrapped", light_even=True, seed_rain=0.0, climate="fixed")
    r = make(recipe(REP), ground, lib=lib, **cfg)
    m, st = r.model, r.init_state(0)
    if ("sapcurve" in on) != ("treecurve" in on):
        split_wet_growth(m, "sapcurve" in on)
    if "quickbirch" in on:  # only birch takes its lowland years to 1.3 m
        j = r.lib.names.index("birch")
        years = r.params["sd_years"]
        assert np.isclose(years[j], rates.SEEDLING_YEARS_HILL["birch"])
        r.params = r.params | {"sd_years": years.at[j].set(rates.SEEDLING_YEARS["birch"])}
    if "leafless" in on:  # half the moment is twice the anchorage: the rule reads only their ratio
        r.params = r.params | {"creg": r.params["creg"] * jnp.asarray([1.0 if k in EVERGREEN else 2.0 for k in r.lib.names])}
    live = m.live(r.params)
    order = np.random.default_rng(7).permutation(M * M)  # mix_cell's
    cells = [KINDS[i % len(KINDS)] for i in order]
    if "seeds" in on:
        count = NEAR | ({"birch": 4} if "fair" in on else {"pine": 5, "birch": 1} if "pure" in on else {}) | ({"rowan": 4} if "berry" in on else {})
        if "wide" in on:
            count = {"pine": 16, "birch": 16 if "pure" not in on else 1, "rowan": 1}
        near = [k for k, n in count.items() for _ in range(n)]
        cells = [near[i] if i < len(near) else None for i in order]
        if sources is not None:
            # Preserve the original pine, birch and rowan locations as each expands.
            b, r_count = sources
            if b not in (2, 4) or r_count not in (1, 4) or M != 4:
                raise ValueError(sources)
            near = ["pine"] * 4 + ["birch"] * 2 + ["rowan"] + ["birch" if b == 4 else None] * 2 + ["rowan"] * (r_count - 1)
            cells = [near[i] if i < len(near) else None for i in order]
        if "wide" in on and "mixed" not in on:  # blocks: pine's 4 x 4 cells and birch's, 1 km apart each way across the wrapped edge; rowan between
            cells = [None] * M * M
            for i in range(16):
                cells[(2 + i // 4) * M + 2 + i % 4] = "pine"
                if "pure" not in on or i == 0:
                    cells[(10 + i // 4) * M + 10 + i % 4] = "birch"
            cells[8 * M + 8] = "rowan"
    for k in dict.fromkeys(c for c in cells if c):
        q = {a: jnp.asarray(np.asarray(b)[r.lib.names.index(k)]) for a, b in live.items()}
        h = float(min(18.0, 0.8 * float(q["h_max"])))
        cover = 1.0 if "grown" in on and not ("seeds" in on and k == "rowan") else 0.1  # rowan is near as a scattering, never as a wood
        want = np.zeros(st["frac"].shape)
        for i, c in enumerate(cells):
            if c == k:
                want[i // M, i % M] = cover * 900.0 / float(rates.crown_area(jnp.asarray(h), q))
        st, _ = r.plant(st, k, want * (np.asarray(st["frac"]) > 0), h, seed=seed, year=0)
    if audit:
        return audit(r, st, seed, read, arm, end)
    yr, at = 0, {}
    for t in read:
        st, raw, _ = r.run(range(yr, t), state=st, seed=seed)
        yr = t
        fell = raw[..., RAW.index("felled")].reshape(-1, raw.shape[-2]).sum(0) / M**2  # stems a hectare since the last reading
        h, n, q, _ = m._elements(st, live)
        h = np.asarray(h)
        n = np.broadcast_to(np.asarray(n), h.shape) * np.asarray(m.speaks(st["frac"]))[..., None]
        d = np.asarray(st["d"]) if "d" in st else np.asarray(rates.stem_dbh(jnp.asarray(h), q))
        tx = np.asarray(st["tx"])
        ba = [float((n * np.pi * (d / 200) ** 2 * (tx == j)).sum()) / (M * cell / 100) ** 2 for j in range(len(r.lib.names))]
        young, big = ([round(float((n * on_ * (tx == j)).sum()) / (M * cell / 100) ** 2, 1) for j in range(len(r.lib.names))]
                      for on_ in ((d >= 5) & (d < 10), d >= 10))  # stems a hectare, as pinewood_shares.py counts them
        full = int((np.asarray(st["n"]) > 0).sum(-1).max())
        assert np.isfinite(ba).all()
        at[t] = {"ba": dict(zip(r.lib.names, np.round(ba, 3).tolist())), "slots": full, "young": dict(zip(r.lib.names, young)), "big": dict(zip(r.lib.names, big)), "felled": dict(zip(r.lib.names, np.round(fell, 2).tolist()))}
    print(json.dumps({"arm": arm, "end": end, "seed": seed, "depth_m": float(depth.mean()) if "bog" in on else None, "name": name, "at": at, "seconds": round(time.time() - t0)}), flush=True)


def every(out, side, arms):
    cores, jobs = Queue(), [(a, e, s) for s in ("1", "2", "3") for a in arms for e in ("low", "high")]
    for i in range(side):  # two cores a run, before jax starts a thread for every core of the host
        cores.put(f"{2 * i},{2 * i + 1}")

    def go(job):
        c = cores.get()
        try:
            return job, subprocess.run(["taskset", "-c", c, sys.executable, __file__, "one", *job], capture_output=True, text=True)
        finally:
            cores.put(c)

    with ThreadPoolExecutor(side) as ex, open(out, "w") as f:
        for job, o in ex.map(go, jobs):
            rows = [x for x in o.stdout.splitlines() if x.startswith("{")]
            if o.returncode or not rows:
                print("FAILED", job, o.stderr[-600:], flush=True)
            for x in rows:
                f.write(x + "\n")
                f.flush()


def tell(out):
    runs = defaultdict(dict)
    for ln in open(out):
        x = json.loads(ln)
        runs[x["arm"], x["end"]][x["seed"]] = x["at"]
    pct = lambda ba, k: 100 * ba[k] / max(sum(ba.values()), 1e-9)  # noqa: E731
    for end in ("low", "high"):
        for t in next(iter(runs.values()))[1]:
            print(f"\n{end} end, year {t}: pine % of trunk area by seed [less its base]; birch %, rowan %, rest %, m2/ha: means of seeds; most slots")
            for (a, e), by in runs.items():
                if e != end:
                    continue
                base = runs.get((re.split("[+-]", a)[0], end), {})
                b = {s: by[s][t]["ba"] for s in sorted(by)}
                p = {s: pct(b[s], "pine") for s in b}
                less = [round(p[s] - pct(base[s][t]["ba"], "pine")) for s in p if s in base]
                mean = {k: np.mean([pct(x, k) for x in b.values()]) for k in KINDS}
                rest = 100 - mean["pine"] - mean["birch"] - mean["rowan"]
                top = max((k for k in KINDS if k not in ("pine", "birch", "rowan")), key=mean.get)
                print(f"  {a:14s} {[round(v) for v in p.values()]} {less}  birch {mean['birch']:.0f} rowan {mean['rowan']:.0f} rest {rest:.0f} ({top} {mean[top]:.0f})"
                      f"  {np.mean([sum(x.values()) for x in b.values()]):.0f} m2/ha  {max(by[s][t]['slots'] for s in by)}")


if __name__ == "__main__":
    if sys.argv[1] == "one":
        one(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    elif sys.argv[1] == "all":
        every(sys.argv[2], int(sys.argv[3]), sys.argv[4].split(",") if len(sys.argv) > 4 else ARMS)
    else:
        tell(sys.argv[2])
