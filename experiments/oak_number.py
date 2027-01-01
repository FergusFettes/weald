"""Building #9. Oak's own young_m2, low, middle and high, from counts alone (oak_number.yaml).

uv run --no-project python experiments/oak_number.py      (every count, the rule, and what each choice in it moves)

Steps are young-ruler-1.py's: multiplied, their spreads added in squares on a log scale. Each is (low, middle, high).
"""
import math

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


if __name__ == "__main__":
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
    old = through(n, up, AGED_40, crown, count)
    say("France on 40-year steps, alone", old)
    say("  and with Labbra", pooled([got["Labbra"], old]))
    thin = through(n, up, AGED_16, (.55, .4, .25), count)
    say("France with oak half the old wood", pooled([got["Labbra"], thin]))
    for kind, number, ratio in (("ash", .11, (25, 11, 6)), ("beech", .3, (5, 2.2, .6))):
        say(f"Sweden's ratio under {kind} at its middle", [number / r for r in ratio])
