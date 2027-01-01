"""Building #9. Young past 1.3 m in weald's standing woods beside one Swedish inventory, and oak's shortfall parted into
number and light door (oak_like_for_like.yaml). Reads the runs of oak_counted.py.

uv run python experiments/oak_like_for_like.py [ends | thin | door | lit | leaf]
"""
import os
import sys
from pathlib import Path

import numpy as np
import oak_first as O

ENDS = Path(os.environ.get("OAK_ENDS", Path.home() / "tmp/oak-ends"))
ARMS = Path(os.environ.get("OAK_COUNTED", Path.home() / "tmp/oak-counted"))
KINDS = ("oak", "ash", "beech")
# young-in-gaps-1.md, 2 and 2b (Gotmark 2005). Young past 1.3 m a year a m2 of crown: low, middle, high; and young a grown tree
SWEDEN = {"oak": (0.0009, 0.0023, 0.0068), "ash": (0.0091, 0.0252, 0.0710), "beech": (0.0020, 0.0049, 0.0148)}
BY_TREE = {"oak": 146 / 107, "ash": 234 / 20.6, "beech": 364 / 123}
GROWN = {"oak": 107.0, "ash": 20.6}  # a ha over 15 cm
NEW = "oak0.037_ash0.42_beech0.22_none"
FROM, TRUNK = 50, (25.0, 35.0)


def col(z, key, k):
    return z[key][:, list(z["names"]).index(k)]


def years(z, how):
    """Which years count, and how far the worst of oak and ash stands from Sweden's grown trees there (a factor)."""
    y = np.arange(len(z["floor"]))
    off = np.stack([np.abs(np.log(np.maximum(col(z, "grown_15cm", k), 1e-3) / v)) for k, v in GROWN.items()])
    if how == "whole run":
        on = y >= 300
    elif how == "grown trees as Sweden's":
        on = np.isin(y, FROM + np.argsort(off.sum(0)[FROM:], kind="stable")[:100])
    else:
        on = (y >= FROM) & (z["trunk"].sum(1) >= TRUNK[0]) & (z["trunk"].sum(1) <= TRUNK[1])
    return on, float(np.exp(off[:, on].mean(1).max())) if on.any() else np.nan


def flows(zs, how):
    on = [years(z, how) for z in zs]
    use = [(z, w) for z, (w, _) in zip(zs, on) if w.any()]
    if not use:
        return None

    def s(key, k):
        return sum(float(col(z, key, k)[w].sum()) for z, w in use) or np.nan  # a kind that is gone has no rate
    n = sum(w.sum() for _, w in use)
    return {"crown": {k: s("past_1_3m", k) / s("crown", k) for k in KINDS}, "tree": {k: s("young_4_9cm", k) / s("grown_15cm", k) for k in KINDS},
            "grown": {k: s("grown_15cm", k) / n for k in KINDS}, "floor": np.mean([z["floor"][w].mean() for z, w in use]),
            "trunk": np.mean([z["trunk"][w].sum(1).mean() for z, w in use]), "years": [(int(np.flatnonzero(w)[0]), int(np.flatnonzero(w)[-1]), int(w.sum())) for _, w in use],
            "off": max(o for _, o in on if np.isfinite(o)),
            "steps": {k: {a: s(a, k) / s("crown", k) for a in ("offered", "past_light", "let_in", "past_1_3m")} for k in KINDS}}


def ends(hows=("whole run", "grown trees as Sweden's", "trunk 25 to 35 m2"), thin="", woods=("lakes", "lowland")):
    for how in hows:
        for wood in woods:
            for arm, name, where in (("low" + thin, "low", ENDS), ("ruler" + thin, "middle", ENDS), ("today" + thin, "high", ENDS),
                                     (NEW + thin, "set to Sweden", ENDS if thin else ARMS)):
                O.OUT = where
                if not (zs := O.load_runs(wood, arm)):
                    continue
                f = flows(zs, how)
                if f is None:
                    print(f"{how} | {wood} {name}: no such years")
                    continue
                say = []
                for k in KINDS:
                    lo, mid, hi = SWEDEN[k]
                    say.append(f"{k} {f['crown'][k]:.5f} (x{f['crown'][k] / mid:.2f}{'' if lo <= f['crown'][k] <= hi else ' OUT'}) tree {f['tree'][k]:.2f} (x{f['tree'][k] / BY_TREE[k]:.2f})")
                miss = [np.mean([abs(np.log(f[a][k] / b[k])) for k in KINDS]) for a, b in (("crown", {k: v[1] for k, v in SWEDEN.items()}), ("tree", BY_TREE))]
                print(f"{how} | {wood} {name}: " + "; ".join(say) + f" | mean miss x{np.exp(miss[0]):.1f} crown, x{np.exp(miss[1]):.1f} tree | floor {100 * f['floor']:.1f} %, trunk {f['trunk']:.0f}, grown "
                      + " ".join(f"{k} {v:.0f}" for k, v in f["grown"].items()) + f", off x{f['off']:.1f}, years {f['years']}")


def thin():
    ends(("whole run",), "_thin")
    door((("whole run", "_thin", ENDS),))


def lit():
    ends(("whole run",), "_lit", ("lowland",))


def leaf():
    print("ln of light lost to leaf under 5 m, 5 to 15, over 15; floor light as it is, without leaf under 5 m, without trees under 5 m")
    for arm in ("low_lit", "ruler_lit", "today_lit", "ruler", "ruler_thin"):
        for p in sorted(ENDS.glob(f"lowland-{arm}-[0-9].npz")):
            if "leaves" in (z := np.load(p)):
                v = z["leaves"][300:].mean(0)
                print(f"  {p.stem}: " + " ".join(f"{x:.2f}" for x in v[:3]) + " | " + " ".join(f"{100 * x:.1f}" for x in v[3:]) + f" % | trunk {z['trunk'][300:].sum(1).mean():.0f}")


def door(reads=(("whole run", "", ARMS), ("trunk 25 to 35 m2", "", ARMS))):
    import jax.numpy as jnp

    from weald.processes import rates
    from weald.run.boxes import BOXES
    bar = {k: 0.0 for k in KINDS}
    r = O.make("lowland", "today", 1)
    for k in KINDS:
        bar[k] = float(np.ravel(rates.est_threshold(r.model.params0))[list(r.model.taxa).index(k)])
    print("light door, share let past at floor light 3.7 5 7 10 14 %, est_light", BOXES.get("est_light"))
    curve = {k: [float(rates.light_response(jnp.asarray(v), bar[k])) for v in (0.037, 0.05, 0.07, 0.10, 0.14)] for k in KINDS}
    for k in KINDS:
        print(f"  {k}: bar {bar[k]:.3f}, " + " ".join(f"{v:.3f}" for v in curve[k]))
    for how, tail, where in reads:
        for wood in ("lakes", "lowland"):
            O.OUT = where
            if f := flows(O.load_runs(wood, NEW + tail), how):
                print(f"{how} | {wood}, floor {100 * f['floor']:.1f} %")
                for k in KINDS:
                    s, mid = f["steps"][k], SWEDEN[k][1]
                    d, rest = s["past_light"] / s["offered"], s["past_1_3m"] / s["past_light"]
                    need = mid / (s["offered"] * rest)
                    light = np.linspace(0, 1, 2001)
                    at = light[np.argmax(np.asarray(rates.light_response(jnp.asarray(light), bar[k])) >= need)] if need < 1 else np.nan
                    print(f"  {k}: number {s['offered']:.4f} x door {d:.3f} x rest {rest:.2f} = {s['past_1_3m']:.5f}, {mid / s['past_1_3m']:.2f} short; door to close it {need:.3f}, an even floor at {100 * at:.1f} %; "
                          f"or the number at this door {mid / (d * rest):.3f}; at 10 % {mid / (curve[k][3] * rest):.4f}, at 14 % {mid / (curve[k][4] * rest):.4f}")


if __name__ == "__main__":
    {"ends": ends, "thin": thin, "door": door, "lit": lit, "leaf": leaf}[sys.argv[1] if sys.argv[1:] else "ends"]()
