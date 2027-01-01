"""Building #1. Is weald's closed floor too dark for its trunk, and what closes the roof again after one thinning? (dark_floor.yaml)

uv run python experiments/dark_floor.py run KIND SEED     (KIND oak | beech | ash | pine | birch | mixed; OAK_OUT, ~/tmp/dark-floor; about a minute)
uv run python experiments/dark_floor.py table

oak_first.py's lowland bench, 64 stands of 30 m, every kind at the preset's middle, planted with one kind alone at 5,000 a hectare, 2 m tall, or sown with all. At year 120
a copy loses 30 % of its trunk area, by lot among trees over 15 cm; it and the whole wood then run 30 years with the same draws.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import oak_first as O

OUT = Path(os.environ.get("OAK_OUT", Path.home() / "tmp/dark-floor"))
O.SLOTS = int(os.environ.get("SLOTS", 2048))
CUT, AFTER, TAKE, THICK, KINDS = 120, 30, .3, 5000, ("oak", "beech", "ash", "pine", "birch", "mixed")


def run(kind, seed):
    import jax

    from weald.core.model import RAW
    from weald.processes import rates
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

    def look(st, area):
        nonlocal full
        d, leaf, tau = (np.asarray(x, float).reshape(-1, O.SLOTS) if np.ndim(x) == np.ndim(st["n"]) and np.shape(x)[-1] == O.SLOTS else np.asarray(x, float).ravel() for x in trees(st, area))
        n = np.asarray(st["n"], float).reshape(-1, O.SLOTS)
        assert np.allclose(leaf.sum(1), tau, rtol=1e-3, atol=1e-4), "leaf by tree does not add up to the stand's"
        full = max(full, int((n > 0).sum(1).max()))
        where, slot = np.nonzero(n > 0)
        tag = np.asarray(st["vig"]).reshape(-1, O.SLOTS)[where, slot]
        names = [(int(a), float(b)) for a, b in zip(where, tag)]
        assert len(set(names)) == len(names), "two trees share a tag"
        return dict(zip(names, leaf[where, slot] / len(n))), np.pi / 4e4 * (d**2 * n).sum() / (len(n) * .09), np.exp(-leaf.sum(1))
    def stems(st, area):
        """Stems over 7 cm a hectare and their mean thickness by trunk area, cm."""
        d, n = np.asarray(trees(st, area)[0]), np.asarray(st["n"], float)
        big = n * (d >= O.BIG)
        return big.sum() / (O.M**2 * .09), np.sqrt((big * d**2).sum() / max(big.sum(), 1e-9))
    track = []
    for y in range(0, CUT, 10):
        st, raw, area = r.run(range(y, y + 10), state=st, seed=seed)
        area = jax.numpy.asarray(area)[-1]
        _, trunk, light = look(st, area)
        track.append((y + 10, trunk, light.mean(), np.median(light), *stems(st, area)))
    before, trunk, light = look(st, area)
    d = np.asarray(trees(st, area)[0])
    n = np.asarray(st["n"]).copy()
    ba = (d**2 * n).ravel()
    lot = np.random.default_rng([16, seed]).permutation(np.flatnonzero((ba > 0) & (d.ravel() > 15)))
    n.ravel()[lot[:np.searchsorted(np.cumsum(ba[lot]), TAKE * ba.sum()) + 1]] = 0
    cut = st | {"n": jax.numpy.asarray(n)}
    whole, old, rows = st, set(look(cut, area)[0]), []
    for y in range(CUT, CUT + AFTER + 1):
        a, ga, la = look(whole, area)
        b, gb, lb = look(cut, area)
        gone = set(before) - old
        rows.append([y - CUT, ga, gb, la.mean(), lb.mean(), sum(a.values()), sum(b.values()),
                     sum(v for k, v in a.items() if k in gone),  # the whole wood's leaf on the trees the cut took
                     sum(v - a[k] for k, v in b.items() if k in old and k in a),  # more leaf on the same trees
                     sum(v for k, v in b.items() if k in old and k not in a) - sum(v for k, v in a.items() if k in old and k not in b),  # trees living longer
                     sum(v for k, v in b.items() if k not in old) - sum(v for k, v in a.items() if k not in before),  # trees come since
                     sum(v for k, v in b.items() if k not in old)])
        if y < CUT + AFTER:
            whole = r.run(range(y, y + 1), state=whole, seed=seed, continuing=True)[0]
            cut = r.run(range(y, y + 1), state=cut, seed=seed, continuing=True)[0]
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{kind}-{seed}.npz", track=np.array(track), rows=np.array(rows), full=full, light=light, raw=len(RAW))
    print(kind, seed, f"fullest stand {full} of {O.SLOTS}, {time.time() - t0:.0f} s", flush=True)


def table():
    for kind in KINDS:
        zs = [np.load(p) for p in sorted(OUT.glob(f"{kind}-[0-9].npz"))]
        if not zs:
            continue
        t, w = np.mean([z["track"] for z in zs], 0), np.mean([z["rows"] for z in zs], 0)
        print(f"\n{kind}, {len(zs)} seeds, fullest {max(int(z['full']) for z in zs)}\n  closed: " + " | ".join(
            f"{int(y)}: {g:.0f} m2 {100 * m:.1f} % ({-np.log(m) / g:.3f}), {s:.0f} a ha of {d:.0f} cm" for y, g, m, _, s, d in t[[3, 5, 7, 9, 11]]))
        print("  year after | trunk whole, cut | floor % whole, cut | leaf x dimming whole, cut | share of the cut leaf made good: same trees, living longer, new trees | sum")
        for i in (0, 1, 2, 3, 5, 10, 20, 30):
            y, ga, gb, la, lb, a, b, gone, same, longer, new, _ = w[i]
            print(f"  {int(y):2d} | {ga:.1f} {gb:.1f} | {100 * la:.1f} {100 * lb:.1f} | {a:.2f} {b:.2f} | {same / gone:+.2f} {longer / gone:+.2f} {new / gone:+.2f} | {1 - (a - b) / gone:.2f}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"] and len(sys.argv) == 4 and sys.argv[2] in KINDS:
        run(sys.argv[2], int(sys.argv[3]))
    elif sys.argv[1:] == ["table"]:
        table()
    else:
        sys.exit(__doc__)
