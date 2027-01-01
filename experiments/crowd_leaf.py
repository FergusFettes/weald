"""Building #1. Is pure beech's 50 m2 held up by leaf, or by too few deaths? Stand leaf, and the trunk, leaf and deaths of trees that have stopped growing. (two_paces.yaml, leaf or deaths)

uv run python experiments/crowd_leaf.py run KIND PEAK     (oak_pace.py's benches, 10,000 a hectare, seed 1, 65 years; about half a minute)
uv run python experiments/crowd_leaf.py line     (stems beside thickness from oak_pace.py's stored runs, on Reineke's slope of 1.605)
"""
import sys

import dark_floor as D
import numpy as np
import oak_first as O
import oak_pace as P

MEASURED = {"oak, Slovakia at 42, 57": ((3674, 10.3), (1887, 15.7)), "beech, Kalsa at 37, 45, 55, 65": ((3760, 9.9), (2496, 12.9), (1524, 17.4), (816, 23.8)),
            "beech, Dobroc at 20, 50": ((5316, 6.0), (1191, 18.2)), "beech, Lukov at 50": ((1576, 16.3),), "beech, France at 33 to 36": ((1291, 19.5), (1893, 16.0), (3036, 13.7), (3778, 11.3))}


def line(n, d):
    return n * (d / 25) ** 1.605


def run(kind, peak):
    import jax

    from weald.processes import rates
    O.gusts = D.calm
    arm = "ruler"
    if peak == "two":
        arm = "ruler_two"
        O.ARMS[arm] = O.ARMS["ruler"] | {"height_growth": "split", "open_pace": True}
    else:
        rates.KG_PEAK = (rates.KG_PEAK[0], float(peak))
    r = O.make("lowland", arm, 1)
    m = r.model
    st = r.init_state(0)
    st, _ = r.plant(st, kind, 10000 * .09 * (np.asarray(st["frac"]) > 0), 2.0, seed=1, year=0)
    live = m.live(r.params)
    area = m.stand_area(st["frac"])
    assert m.cfg.canopy == "forclim1994"

    @jax.jit
    def size(st):
        h, n, q, _ = m._elements(st, live)
        return h, rates.stem_dbh(h, q), n * m._leaf94(h, n, q, area)
    was, sums = None, {}
    for y in range(66):
        h, d, leaf = (np.asarray(x, float).reshape(-1, O.SLOTS) for x in size(st))
        n = np.asarray(st["n"]).reshape(-1, O.SLOTS)
        if was is not None:
            alive = (n > 0) & (d >= was[0] - 1e-6)
            stopped, ba = alive & (d - was[0] < .03), np.pi / 4e4 * d**2 * alive
            gone = np.pi / 4e4 * (was[0]**2 * (was[1] & ~alive)).sum() / P.HA
            sums[y] = (ba.sum() / P.HA, ba[stopped].sum() / ba.sum(), leaf[alive].sum() / P.HA / 1e4, leaf[stopped].sum() / max(leaf[alive].sum(), 1e-9), gone,
                       np.average(h, weights=alive * (abs(d - 18) < 2) + 1e-12))
        was = (d, n > 0)
        if y < 65:
            st = r.run(range(y, y + 1), state=st, seed=1, continuing=y > 0)[0]
    for a, b in ((18, 23), (35, 40), (48, 53), (60, 66)):
        v = np.mean([sums[y] for y in range(a, b)], 0)
        print(f"{kind} {peak}, {a} to {b - 1} years: trunk {v[0]:.1f} m2, {100 * v[1]:.0f} % in stopped trees | leaf {v[2]:.2f}, {100 * v[3]:.0f} % on stopped trees | dies {v[4]:.2f} m2 a year"
              f" | height at 18 cm {v[5]:.1f} m", flush=True)


def lines():
    for k, v in MEASURED.items():
        print(f"{k}: " + " ".join(f"{line(*x):.0f}" for x in v))
    for kind in ("oak", "beech"):
        for peak in (2.0, 1.0, "two"):
            z = np.mean([np.load(p)["rows"] for p in sorted(P.OUT.glob(f"{P.name(10000, kind, peak)}-[0-9].npz"))], 0)
            at = [float(np.interp(c, z[:, 3], [line(n, d) for n, d in zip(z[:, 1], z[:, 3])])) for c in (10, 13, 17, 23)]
            print(f"{kind} {peak}: at 10, 13, 17, 23 cm " + " ".join(f"{x:.0f}" for x in at))


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"] and len(sys.argv) == 4:
        run(sys.argv[2], sys.argv[3])
    elif sys.argv[1:] == ["line"]:
        lines()
    else:
        sys.exit(__doc__)
