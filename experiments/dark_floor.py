"""Building #1. Is weald's closed floor too dark for its trunk, and what closes the roof again after one thinning? (dark_floor.yaml)

uv run python experiments/dark_floor.py run KIND SEED     (KIND oak | beech | ash | pine | birch | mixed | catenaia | catenaia_own | champenoux | oak_old; OAK_OUT, ~/tmp/dark-floor; about a minute)
uv run python experiments/dark_floor.py table

oak_first.py's lowland bench, 64 stands of 30 m, every kind at the preset's middle, planted with one kind alone at 5,000 a hectare, 2 m tall, or sown with all. At year 120
a copy loses 30 % of its trunk area, by lot among trees over 15 cm; it and the whole wood then run 30 years with the same draws. No gales.
catenaia, champenoux: the same as two measured cuts, beech at 57 years from below and oak at 43 from the biggest down.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import oak_first as O

OUT = Path(os.environ.get("OAK_OUT", Path.home() / "tmp/dark-floor"))
O.SLOTS = int(os.environ.get("SLOTS", 2048))
AFTER, THICK = 30, 5000
CUTS = {k: (k, 120, .3, "lot") for k in ("oak", "beech", "ash", "pine", "birch", "mixed")}  # kind, year, share of trunk taken, which trees first
CUTS |= {"catenaia": ("beech", 57, .29, "small"), "champenoux": ("oak", 43, .35, "big")}  # as two measured cuts (light-after-thinning-1.md)
CUTS |= {"catenaia_own": ("beech", 57, .29, "small"), "oak_old": ("oak", 210, .3, "lot")}  # the first at its own trunk area; oak to the French stands' ages
OWN = {"catenaia_own": (40, 33.5)}  # year from which, and m2 a ha at which, a wood is held every year until its cut, by the same share of every thickness


def calm(wood, seed, gusts=O.gusts):
    """No gale: the measured woods tell of none, and one blows down half a young beech wood here."""
    blow, blow_50 = gusts(wood, seed)
    return np.ones_like(blow), blow_50


def run(name, seed):
    import jax

    from weald.processes import rates
    kind, cut_at, share, first = CUTS[name]
    O.gusts = calm
    t0, r = time.time(), O.make("lowland", "ruler", seed)
    if kind == "mixed":
        st = O.A.sow(r, O.M, seed)
    else:
        st = r.init_state(0)
        st, _ = r.plant(st, kind, THICK * .09 * (np.asarray(st["frac"]) > 0), 2.0, seed=seed, year=0)
    live, full = r.model.live(r.params), 0

    @jax.jit
    def trees(st, area):
        h, n, q, _ = r.model._elements(st, live)
        leaf = n * r.model._leaf94(h, n, q, area) * rates.K_LATT / area[..., None]
        return rates.stem_dbh(h, q), leaf, r.model._tau(st, h, n, q, area).sum(-1)

    def look(st, area, was=None):
        """was: the look before, a year ago. A tree is its slot, and a new one where the slot was empty or its trunk is thinner than it was."""
        nonlocal full
        d, leaf, tau = (np.asarray(x, float) for x in trees(st, area))
        d, leaf, n = (np.asarray(x, float).reshape(-1, O.SLOTS) for x in (d, leaf, st["n"]))
        assert np.allclose(leaf.sum(1), tau.ravel(), rtol=1e-3, atol=1e-4), "leaf by tree does not add up to the stand's"
        full = max(full, int((n > 0).sum(1).max()))
        here, tx = n > 0, np.asarray(st["tx"]).reshape(-1, O.SLOTS)
        old = here if was is None else here & was["old"] & (tx == was["tx"]) & (d >= was["d"] - 1e-6)
        return dict(old=old, tx=tx, d=d, leaf=leaf / len(n), trunk=np.pi / 4e4 * (d**2 * n).sum() / (len(n) * .09), light=np.exp(-leaf.sum(1)))
    def stems(st, area):
        """Stems over 7 cm a hectare and their mean thickness by trunk area, cm."""
        d, n = np.asarray(trees(st, area)[0]), np.asarray(st["n"], float)
        big = n * (d >= O.BIG)
        return big.sum() / (O.M**2 * .09), np.sqrt((big * d**2).sum() / max(big.sum(), 1e-9))
    track = []
    since, own = OWN.get(name, (cut_at, 0))
    for y in [*range(0, since, 10), *range(since, cut_at)]:
        to = min(y + 10, cut_at) if y < since else y + 1
        st, raw, area = r.run(range(y, to), state=st, seed=seed, continuing=y > since)
        area = jax.numpy.asarray(area)[-1]
        v = look(st, area)
        if y >= since and v["trunk"] > own:
            n = np.asarray(st["n"]).copy()
            n.ravel()[O.even(n, np.asarray(trees(st, area)[0]), np.asarray(st["tx"]), (v["trunk"] - own) * O.M**2 * .09 * 4e4 / np.pi, np.random.default_rng([17, seed, y]))] = 0
            st = st | {"n": jax.numpy.asarray(n)}
            v = look(st, area)
        track.append((to, v["trunk"], v["light"].mean(), np.median(v["light"]), *stems(st, area)))
    n = np.asarray(st["n"]).copy()
    d = np.asarray(trees(st, area)[0]).ravel()
    ba = d**2 * n.ravel()
    lot = np.random.default_rng([16, seed]).permutation(np.flatnonzero((ba > 0) & (d > (15 if first == "lot" else 0))))
    lot = lot if first == "lot" else lot[np.argsort(d[lot] * (1 if first == "small" else -1), kind="stable")]
    n.ravel()[lot[:np.searchsorted(np.cumsum(ba[lot]), share * ba.sum()) + 1]] = 0
    whole, cut, rows = st, st | {"n": jax.numpy.asarray(n)}, []
    a, b = look(whole, area), look(cut, area)
    left = b["old"]
    for y in range(cut_at, cut_at + AFTER + 1):
        la, lb, both = a["leaf"], b["leaf"], left & a["old"] & b["old"]
        rows.append([y - cut_at, a["trunk"], b["trunk"], a["light"].mean(), b["light"].mean(), la.sum(), lb.sum(),
                     la[a["old"] & ~left].sum(),  # the whole wood's leaf on the trees the cut took
                     (lb - la)[both].sum(),  # more leaf on the same trees
                     lb[left & b["old"] & ~a["old"]].sum() - la[left & a["old"] & ~b["old"]].sum(),  # trees living longer
                     lb[~b["old"]].sum() - la[~a["old"]].sum(),  # trees come since
                     lb[~b["old"]].sum()])
        if y < cut_at + AFTER:
            whole, cut = (r.run(range(y, y + 1), state=x, seed=seed, continuing=True)[0] for x in (whole, cut))
            a, b = look(whole, area, a), look(cut, area, b)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{name}-{seed}.npz", track=np.array(track), rows=np.array(rows), full=full)
    print(name, seed, f"fullest stand {full} of {O.SLOTS}, {time.time() - t0:.0f} s", flush=True)


def table():
    for kind in CUTS:
        zs = [np.load(p) for p in sorted(OUT.glob(f"{kind}-[0-9].npz"))]
        if not zs:
            continue
        t, w = np.mean([z["track"] for z in zs], 0), np.mean([z["rows"] for z in zs], 0)
        print(f"\n{kind}, {len(zs)} seeds, fullest {max(int(z['full']) for z in zs)}\n  closed: " + " | ".join(
            f"{int(y)}: {g:.0f} m2 {100 * m:.1f} % ({-np.log(m) / g:.3f}), {s:.0f} a ha of {d:.0f} cm" for y, g, m, _, s, d in t[3::2 if len(t) < 30 else 1] if y % 10 == 0 or y == CUTS[kind][1]))
        print("  year after | trunk whole, cut | floor % whole, cut | leaf x dimming whole, cut | share of the cut leaf made good: same trees, living longer, new trees | sum")
        for i in (0, 1, 2, 3, 5, 10, 20, 30):
            y, ga, gb, la, lb, a, b, gone, same, longer, new, _ = w[i]
            print(f"  {int(y):2d} | {ga:.1f} {gb:.1f} | {100 * la:.1f} {100 * lb:.1f} | {a:.2f} {b:.2f} | {same / gone:+.2f} {longer / gone:+.2f} {new / gone:+.2f} | {1 - (a - b) / gone:.2f}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"] and len(sys.argv) == 4 and sys.argv[2] in CUTS:
        run(sys.argv[2], int(sys.argv[3]))
    elif sys.argv[1:] == ["table"]:
        table()
    else:
        sys.exit(__doc__)
