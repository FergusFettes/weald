"""Building #9. Oak's own young_m2, low, middle and high, from counts alone (oak_number.yaml).

uv run --no-project python experiments/oak_number.py      (every count, the rule, and what each choice in it moves)
uv run python experiments/oak_number.py runs              (oak_counted.py's runs in OAK_OUT, ~/tmp/oak-number: how oak stands, and which step loses it)

Steps are young-ruler-1.py's: multiplied, their spreads added in squares on a log scale. Each is (low, middle, high).
"""
import math
import os
import sys
from pathlib import Path

ONE = (1, 1, 1)
AGED_16 = dict(came=(1, 2, 5), after=(.5, .9, 1), years=(16, 13, 10))  # the ruler's steps for Halliku, 16 years after the storm
AGED_40 = dict(came=(2, 4, 10), after=(.5, .8, 1), years=(20, 10, 5))  # and for Labbra, 40 years after
GUESSED = (.3, .1, .03)  # crown near where no parent is told
ROWS = {  # young oaks a m2, reach 1.3 m, steps, oak crown near a m2, spread of the count itself
    "Labbra": (.0048, ONE, AGED_40, (.68, .55, .4), ONE),
    "France": (.030, ONE, AGED_16, (.68, .55, .3), (1 / 1.5, 1, 1.5)),
    "Halliku": (.00125, (.7, .9, 1), AGED_16, GUESSED, (.1, 1, 4)),
    "Foxenhole": (.054, (.05, .2, .5), dict(came=ONE, after=ONE, years=(2, 2, 2)), GUESSED, ONE),
    "Garwolin": (.1491, ONE, dict(came=ONE, after=ONE, years=(20, 10, 5)), (.3, .24, .15), ONE),
}
ADMITTED = ("Labbra", "France")


def through(n, up, steps, crown, count):
    f = [up, steps["came"], steps["after"], tuple(1 / y for y in steps["years"]), tuple(1 / c for c in crown), count]
    mid = n * math.prod(v[1] for v in f)

    def spread(i):
        return math.exp(math.sqrt(sum(math.log(v[i] / v[1]) ** 2 for v in f)))
    return mid / spread(0), mid, mid * spread(2)


def pooled(rows):
    """Geometric mean of the lows, of the middles and of the highs: the guesses are shared between rows, so more rows do not narrow them."""
    return tuple(math.exp(sum(math.log(r[i]) for r in rows) / len(rows)) for i in range(3))


def runs():
    import numpy as np
    import oak_first as O
    O.OUT = Path(os.environ.get("OAK_OUT", Path.home() / "tmp/oak-number"))
    start, end, kinds = slice(290, 300), slice(590, 600), ("oak", "ash", "beech")
    for name in sorted({p.name.rsplit("-", 1)[0] for p in O.OUT.glob("*.npz")}, key=lambda n: (n.split("-")[0], "gaps" in n, "dieback" in n, n)):
        zs = O.load_runs(*name.split("-", 1))
        i = list(zs[0]["names"]).index("oak")
        a, b = (np.array([z["trunk"][w, i].mean() for z in zs]) for w in (start, end))
        share = [100 * z["trunk"][end, i].mean() / z["trunk"][end].mean(0).sum() for z in zs]
        top = np.mean([z["trunk"][end].mean(0) / z["trunk"][end].mean(0).sum() for z in zs], 0)
        print(f"{name}, {len(zs)} seeds | oak at 600 {O.spread(share)} % | over 300 x {b.mean() / a.mean():.2f} {O.spread(b / np.maximum(a, 1e-9), 2)[5:]} | fullest {max(int(z['full']) for z in zs) if 'full' in zs[0] else '?'} | floor "
              f"{np.mean([100 * z['floor'][O.LATE].mean() for z in zs]):.1f} % | " + ", ".join(f"{zs[0]['names'][j]} {100 * top[j]:.0f}" for j in np.argsort(-top)[:4]))

        def of(key, k, zs=zs):
            return sum(O.rate(z, key, k, O.LATE) for z in zs)
        for k in kinds:
            by = [of(s, k) for s in ("crown", "offered", "past_light", "let_in", "past_1.3m", "past_7cm")]
            steps = [100 * y / x if x > 0 else float("nan") for x, y in zip(by[1:], by[2:])]
            print(f"    {k:6s} offered a m2 of crown {by[1] / max(by[0], 1e-12):.4f} | light door {steps[0]:.1f} % | climate {steps[1]:.0f} % | to 1.3 m {steps[2]:.0f} % | 1.3 m to 7 cm {steps[3]:.0f} % | "
                  f"past 1.3 m a m2 of crown {by[4] / max(by[0], 1e-12):.5f}")


if __name__ == "__main__" and sys.argv[1:] == ["runs"]:
    runs()
elif __name__ == "__main__":
    def say(name, r):
        print(f"{name:42s}" + " | ".join(f"{v:.2g}" for v in r))
    got = {k: through(*v) for k, v in ROWS.items()}
    for k, r in got.items():
        say(k + (", admitted" if k in ADMITTED else ", left out"), r)
    say("THE RULE: Labbra and France", pooled([got[k] for k in ADMITTED]))
    print("\nwhat each choice moves")
    for k in ("Halliku", "Garwolin"):
        say(f"with {k} too", pooled([got[j] for j in (*ADMITTED, k)]))
    n, up, _, crown, count = ROWS["France"]
    text = through(n * 344 / 716, up, AGED_16, crown, count)  # the paper's text has 344 oaks a ha over the whole study, its counts 716
    say("France by the paper's text, alone", text)
    say("  and with Labbra", pooled([got["Labbra"], text]))
    say("  and with Labbra and Halliku", pooled([got["Labbra"], text, got["Halliku"]]))
    say("the others' ruler: Labbra and Halliku", pooled([got["Labbra"], got["Halliku"]]))
    old = through(n, up, AGED_40, crown, count)
    say("France on 40-year steps, alone", old)
    say("  and with Labbra", pooled([got["Labbra"], old]))
    thin = through(n, up, AGED_16, (.55, .4, .25), count)
    say("France with oak half the old wood", pooled([got["Labbra"], thin]))
    for kind, number, ratio in (("ash", .11, (25, 11, 6)), ("beech", .3, (5, 2.2, .6))):
        say(f"Sweden's ratio under {kind} at its middle", [number / r for r in ratio])
