"""Building #115. Do weald's waiting seedlings live too long? Six seedling rules, each wood grown 150 years under its own
rule, then ash dieback for 300 with ash's tolerance passed on or not (ash_waiting.yaml).

uv run python experiments/ash_waiting.py run RULE SEED [SEED...]   (a line of JSON an arm, into ~/tmp/ash-waiting/runs)
uv run python experiments/ash_waiting.py table                     (what those lines say)

uv run python experiments/ash_waiting.py pace [M SEED [RULE]]      (the floor light, and the years it really takes to 1.3 m)

Add h0 to a run to do heritability 0 alone.

RULE: today | d06 | d13 | curve | curve_d06 | curve_d13 | door06 | door13 | extra10, or all.
"""
import json
import sys
import time
from pathlib import Path

import ash_tolerance as A
import jax
import numpy as np

OUT = Path.home() / "tmp/ash-waiting/runs"
MARKS, BORN_OVER, START = (100, 300), 20, 0.03
BIG = 7.0  # cm: stems counted as trees of the wood
# Ash's own shade curve at SEEDLING_LIGHTS, anchored on the counts (ash-under-roof-1.md): 0.75 cm a year under a dense closed
# roof and 1.5 under a thin one, over 13 cm a year in the open, so 0.058 at 5 % light and 0.115 at 10. The last two are guesses.
ASH_SHADE = (0.0, 0.058, 0.115, 0.25, 0.60, 1.0)
RULES = {"today": {}, "d06": {"count_once": "standing", "seedling_death": 0.06}, "d13": {"count_once": "standing", "seedling_death": 0.13},
         "curve": {}, "curve_d06": {"count_once": "standing", "seedling_death": 0.06}, "curve_d13": {"count_once": "standing", "seedling_death": 0.13},
         # The entry door (light_response at est_threshold) is weald's own shade loss, taken from counts on open ground, so deaths
         # while waiting charge shade twice. These arms take the door's slope away and keep its threshold, charging it once.
         "door06": {"count_once": "standing", "seedling_death": 0.06}, "door13": {"count_once": "standing", "seedling_death": 0.13},
         "extra10": {"count_once": "extra", "seedling_death": 0.10}}
OWN_CURVE = ("curve", "curve_d06", "curve_d13")
DOOR_OPEN = ("door06", "door13")


def patch(rule):
    """rates patched for an arm: ash on its own counted curve, or the entry door's slope taken away. Undo with the result."""
    from weald.processes import rates
    backs = []
    if rule in OWN_CURVE:
        rates.SEEDLING_SHADE["ash_counted"] = ASH_SHADE
        rates.SEEDLING_SHADE_AS["ash"] = "ash_counted"

        def back_curve():
            rates.SEEDLING_SHADE_AS["ash"] = "pine"
            rates.SEEDLING_SHADE.pop("ash_counted", None)
        backs.append(back_curve)
    if rule in DOOR_OPEN:
        # Entry is the only caller that asks est_threshold for its light bar, and it asks just before it calls
        # light_response, so a flag set there tells the entry door from the growth curve without reading the traced array.
        was_light, was_bar, at_the_door = rates.light_response, rates.est_threshold, []

        def mark(p, _was=was_bar):
            at_the_door.append(True)
            return _was(p)

        def open_door(L, lc, _was=was_light):
            out = _was(L, lc)
            if at_the_door:
                at_the_door.clear()
                return (out > 0) * 1.0  # the threshold stays, the slope goes
            return out
        rates.est_threshold, rates.light_response = mark, open_door

        def back_door():
            rates.est_threshold, rates.light_response = was_bar, was_light
        backs.append(back_door)
    return lambda: [b() for b in backs]


def look(r, st, inherit=None):
    """Every kind: stems and trunk area a ha, waiting seedlings a ha, and the trees followed. Ash: its spared share too.

    Trees and seedlings are held per patch (patch_m2), and each patch speaks for its cell's ground, so both are
    multiplied by speaks() before they are turned into a hectare. "followed" is the raw count, which is what the
    numbers of breeding trees should be read against."""
    from weald.processes import rates
    h, n, q, _ = r.model._elements(st, r.model.live(r.params))
    d, n, tx = np.asarray(rates.stem_dbh(h, q)), np.asarray(n), np.asarray(st["tx"])
    spk = np.asarray(r.model.speaks(st["frac"]))[..., None]
    ha = float(np.asarray(st["frac"]).sum() * r.model.cell_area) / 10000.0
    sdl = np.asarray(st["sdl"]) if "sdl" in st else None
    out = {}
    for i, k in enumerate(r.lib.names):
        is_k = tx == i
        big = is_k & (d > BIG)
        out[k] = {"stems": float((n * big * spk).sum() / ha), "followed": float((n * big).sum()),
                  "trunk": float((np.pi / 4 * (d / 100) ** 2 * n * big * spk).sum() / ha),
                  "seedlings": float((sdl[..., i, :] * spk[..., :1]).sum() / ha) if sdl is not None else None}
    if inherit is not None:
        ash = tx == r.lib.names.index("ash")
        ok = np.asarray(st["tol"]) < np.asarray(rates.spared_line(st["ash_a"], *inherit[:2]))
        out["ash"] |= {"alive": float((n * ash).sum()), "spared": float((n * ash * ok).sum())}  # followed, not a ha
    return out


def born(r, st, years, seed, inherit):
    """Run `years` a year at a time, pooling the chance of being spared of every ash that passes 1.3 m.
    Year by year, not end against start: a recruit that dies before the end is a birth all the same, and leaving
    those out would count the sorting the disease does, not what the young are born with."""
    from weald.processes import rates
    chance = []
    for y in years:
        was = np.asarray(st["tol"])
        st = r.run(range(y, y + 1), state=st, seed=seed)[0]
        now, k = np.asarray(st["tol"]), min(was.shape[-1], st["n"].shape[-1])
        new = np.ones(now.shape, bool)
        new[..., :k] = now[..., :k] != was[..., :k]
        new &= (np.asarray(st["n"]) > 0) & (np.asarray(st["tx"]) == r.lib.names.index("ash"))
        line = np.broadcast_to(np.asarray(rates.spared_line(st["ash_a"], *inherit[:2])), new.shape)
        chance += line[new].tolist()
    return st, [len(chance), float(np.mean(chance)) if chance else None]


def run(rule, seeds, m=8, h2s=(0.0, 0.45), slots=4096):
    from weald.processes.rates import DISEASES
    from weald.run.boxes import BOXES
    OUT.mkdir(parents=True, exist_ok=True)
    back = patch(rule)
    try:
        for seed in seeds:
            t0 = time.time()
            r0 = A.make(m, seed, slots=slots, **RULES[rule])
            grown = r0.run(range(A.GROWN), state=A.sow(r0, m, seed), seed=seed)[0]
            for h2 in h2s:
                inherit = (h2, START, 0.0, 0.0)
                r = A.make(m, seed, disease="high", mortality=(*BOXES["mortality"], *DISEASES), ash_inherit=inherit, slots=slots, **RULES[rule])
                st = r.model.draw_tolerance(grown, r.gcell, seed, A.GROWN)
                row = {"rule": rule, "m": m, "slots": slots, "seed": seed, "h2": h2, "year": {0: look(r, st, inherit)}}
                at = 0
                for mark in MARKS:
                    while at < mark - BORN_OVER:
                        step = min(20, mark - BORN_OVER - at)
                        st = r.run(range(A.GROWN + at, A.GROWN + at + step), state=st, seed=seed)[0]
                        at += step
                    st, got = born(r, st, range(A.GROWN + at, A.GROWN + mark), seed, inherit)
                    at = mark
                    row["year"][mark] = look(r, st, inherit) | {"born": got}
                row["seconds"] = time.time() - t0
                name = f"{rule}-{m}-{slots}-{h2}-{seed}.json"
                (OUT / name).write_text(json.dumps(row))
                last = row["year"][MARKS[-1]]
                print(name, f"ash {last['ash']['alive']:.0f}", f"born {last['born'][1]}", f"{row['seconds']:.0f} s", flush=True)
    finally:
        back()


def pace(m=8, seed=1, rule="today"):
    """Years weald really takes to carry a seedling to 1.3 m, from the dh it steps the bank by, and the wood's floor light."""
    from weald.core.model import RAW
    from weald.processes import rates
    r = A.make(m, seed, observe_light=True, **RULES[rule])
    back = patch(rule)
    try:
        st, raw, area = r.run(range(A.GROWN), state=A.sow(r, m, seed), seed=seed)
        light = (np.asarray(raw)[..., 0, RAW.index("floor")] / np.maximum(np.asarray(area), 1e-9))[-1].ravel()
        light = light[(light > 0) & (light <= 1.001)]
        print(f"{rule}: floor light at year {A.GROWN}: mean {light.mean():.3f} median {np.median(light):.3f} quartiles {np.round(np.percentile(light, [25, 75]), 3)}")
        held = {}
        was = rates.seedling_step

        def catch(sdl, dh, lost, _was=was):
            jax.debug.callback(lambda a, b: held.update(dh=np.asarray(a), lost=np.asarray(b)), dh, lost)
            return _was(sdl, dh, lost)
        rates.seedling_step = catch
        try:
            r.run(range(A.GROWN, A.GROWN + 1), state=st, seed=seed)
        finally:
            rates.seedling_step = was
        got = held["dh"]
        dh = got.reshape(-1, got.shape[-2], got.shape[-1])
        dh = dh[dh.sum(axis=(1, 2)) > 0].mean(0)  # stands with ground
        sdl = np.asarray(st["sdl"])
        print("  kind: years to 1.3 m at the pace it really steps by (open years in brackets), and seedlings a ha")
        for i, k in enumerate(r.lib.names):
            d = float(np.atleast_1d(dh[i]).ravel()[0])
            open_yr = float(np.asarray(r.model.live(r.params)["sd_years"])[i])
            n = sdl[..., i, :].sum() / (float(np.asarray(st["frac"]).sum() * r.model.cell_area) / 10000.0)
            if d > 0:
                print(f"   {k:11s} {rates.H0 / d:6.0f} yr ({open_yr:4.1f} open), realised pace {d * open_yr / rates.H0:.3f}, {n:9.0f} a ha")
    finally:
        back()


def table():
    rows = [json.loads(p.read_text()) for p in sorted(OUT.glob("*.json"))]
    rows = [r for r in rows if r.get("slots") == 4096] or rows
    if not rows:
        sys.exit(f"nothing in {OUT}")
    kinds = [k for k in rows[0]["year"]["0"] if k != "born"]
    def got(rule, h2):
        return [r for r in rows if r["rule"] == rule and r["h2"] == h2]
    print("born: chance of being spared at birth, last 20 years, %. ash: trees alive. Mean [lowest, highest seed]")
    for rule in RULES:
        for h2 in (0.0, 0.45):
            rs = got(rule, h2)
            if not rs:
                continue
            def say(f, d=1, rs=rs):
                v = [f(r) for r in rs]
                v = [x for x in v if x is not None]
                return f"{np.mean(v):.{d}f} [{min(v):.{d}f}, {max(v):.{d}f}]" if v else "none"
            print(f"\n{rule}, h2 {h2} ({len(rs)} seeds, {rs[0]['m']}x{rs[0]['m']})")
            for mark in ("100", "300"):
                thin = sum(r["year"][mark]["ash"]["alive"] < 200 for r in rs)
                print(f"  year {mark}: born {say(lambda r, y=mark: r['year'][y]['born'][1] and 100 * r['year'][y]['born'][1])}"
                      f"  ash {say(lambda r, y=mark: r['year'][y]['ash']['alive'], 0)}"
                      f"  spared {say(lambda r, y=mark: 100 * r['year'][y]['ash']['spared'] / max(r['year'][y]['ash']['alive'], 1))}"
                      + (f"  a ha {say(lambda r, y=mark: r['year'][y]['ash']['stems'], 1)}" if "followed" in rs[0]["year"][mark]["ash"] else "")
                      + (f"  UNDER 200 ASH IN {thin} SEEDS" if thin else ""))
    print("\nEvery kind, mean over seeds, h2 0, ALL A HECTARE (stems over 7 cm | trunk m2 | waiting seedlings)")
    head = [r for r in ("today", "d06", "d13", "curve", "curve_d06", "curve_d13") if got(r, 0.0)]
    print(f"{'kind':11s} {'year':>5s} " + " ".join(f"{h:>26s}" for h in head))
    for mark in ("0", "100", "300"):
        for k in kinds:
            cells = []
            for rule in head:
                rs = got(rule, 0.0)
                v = [r["year"][mark][k] for r in rs]
                cells.append(f"{np.mean([x['stems'] for x in v]):7.0f} {np.mean([x['trunk'] for x in v]):6.1f} {np.mean([x['seedlings'] for x in v]):11.0f}")  # a ha
            if any(float(c.split()[0]) or float(c.split()[2]) for c in cells):
                print(f"{k:11s} {mark:>5s} " + " ".join(cells))
        print()


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"]:
        rules = list(RULES) if sys.argv[2] == "all" else [sys.argv[2]]
        rest = sys.argv[3:]
        h2s = (0.0,) if rest and rest[-1] == "h0" else (0.0, 0.45)
        for rule in rules:
            run(rule, [int(s) for s in rest if s != "h0"], h2s=h2s)
    elif sys.argv[1:2] == ["pace"]:
        pace(*( [int(sys.argv[2]), int(sys.argv[3])] if len(sys.argv) > 3 else []), **({"rule": sys.argv[4]} if len(sys.argv) > 4 else {}))
    elif sys.argv[1:2] == ["table"]:
        table()
    else:
        sys.exit(__doc__)
