"""Building #115. A lowland wood grown 150 years, then ash dieback for 300, with ash's tolerance passed on by seed or not (ash_tolerance.yaml).

M x M cells of a hectare with wrapped edges, one 900 m2 stand each, 14 kinds mixed. Weather and gusts are made up: 9.5 C, 750 mm, one
gust a year from a Gumbel whose 50-year gust is 36 m/s.

uv run python experiments/ash_tolerance.py count M SEED    (the wood before the disease: ash trees and seconds)
uv run python experiments/ash_tolerance.py run main|rest SEED [SEED...]    (a line of JSON an arm and seed, into ~/tmp/ash-tolerance/runs)
uv run python experiments/ash_tolerance.py table           (what those lines say)
uv run python experiments/ash_tolerance.py lag [M SEED]    (how far a newborn's inheritance lags the standing trees, by decade)
uv run python experiments/ash_tolerance.py print            (fingerprint of 60 years with the disease, to hold a changed weald against)"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

KINDS = ["pine", "birch", "rowan", "aspen", "willow", "alder", "oak", "hazel", "juniper", "holly", "ash", "elm", "beech", "lime"]
GROWN = 150
GUST_50, GUST_SCALE = 36.0, 2.7  # m/s
OUT = Path.home() / "tmp/ash-tolerance/runs"
# (disease end, (heritability, starting share, pollen from outside, seed from outside))
MAIN = [("high", (0.0, 0.03, 0.0, 0.0)), ("high", (0.45, 0.03, 0.0, 0.0)), ("high", (0.2, 0.03, 0.0, 0.0)), ("high", (0.45, 0.03, 1.0, 0.0))]
REST = [("high", (0.2, 0.03, 1.0, 0.0)), ("high", (0.45, 0.03, 0.7, 0.0)), ("high", (0.45, 0.03, 0.7, 0.2)), ("high", (0.45, 0.03, 1.0, 0.2)),
        *(("high", (h2, start, pollen, 0.0)) for start in (0.01, 0.05, 0.40) for h2, pollen in ((0.0, 0.0), (0.45, 0.0), (0.45, 1.0))),
        *(("low", (h2, 0.03, pollen, 0.0)) for h2, pollen in ((0.0, 0.0), (0.45, 0.0), (0.45, 1.0)))]
MARKS, BORN_OVER = (100, 300), 20


def ground(m, seed):
    from weald.ground.synthetic import SyntheticGround
    g = SyntheticGround.sites([dict(t_mean=9.5, t_amp=6.2, precip=750.0)] * m, patches=m, cell_m=100.0)
    low = GUST_50 + GUST_SCALE * np.log(-np.log(1 - 1 / 50))
    gusts = np.random.default_rng([115, seed]).gumbel(low, GUST_SCALE, 1000)

    def forcing(years, read=g.forcing):
        f, yy = dict(read(years)), np.asarray(list(years))
        for k, v in f.items():
            if np.ndim(v) >= 4 and np.shape(v)[3] == len(g.classes):
                f[k] = np.ascontiguousarray(np.asarray(v)[:, :, :, [1]])  # the dry class whole
        sh = np.shape(f["t_cold"])
        return f | {"site_fraction": np.ones(sh + (1,)), "gust": np.broadcast_to(gusts[yy][:, None, None, None], sh + (1,)).copy(), "gust_50": np.full(sh + (1,), GUST_50)}
    return type("G", (), {"pet_form": g.pet_form, "grid": g.grid, "classes": (g.classes[1],), "static": g.static,
                          "forcing": staticmethod(forcing), "accept": staticmethod(lambda *a: None)})()


def make(m, seed, **more):
    from weald.bench.common import runner
    from weald.processes.rates import old_oak
    from weald.run.boxes import BOXES
    from weald.taxa.library import load
    g = ground(m, seed)
    cfg = {k: v for k, v in BOXES.items() if not k.startswith(("exposure_", "esc_"))}  # flat ground: no exposure
    cfg |= dict(drought_slopes=g.pet_form, light_even=True, young_end="high", seedling_end="lowland", edges="wrapped", seed_rain=0.0, climate="fixed", wet_rule="limits", leaf_stem="off")
    cfg |= more
    cfg |= old_oak(cfg["young_end"], KINDS, cfg)  # oak as the stored runs had it, unless the caller names its own
    return runner("individuals", g, lib=load("british15").subset(KINDS), **cfg)


def sow(r, m, seed):
    """Each cell starts with one kind, a tenth of its ground under crowns."""
    import jax.numpy as jnp

    from weald.processes import rates
    names, st = list(r.lib.names), r.init_state(0)
    pe = {k: np.asarray(v) for k, v in r.model.live(r.params).items()}
    cell = np.array([KINDS[i % len(KINDS)] for i in np.random.default_rng(7).permutation(m * m)])
    for k in KINDS:
        q = {a: jnp.asarray(b[names.index(k)]) for a, b in pe.items()}
        h = float(min(18.0, 0.8 * float(q["h_max"])))
        want = np.zeros(st["frac"].shape)
        want.reshape(m * m, -1)[cell == k] = 0.1 * 900.0 / float(rates.crown_area(jnp.asarray(h), q))
        st, _ = r.plant(st, k, want * (np.asarray(st["frac"]) > 0), h, seed=seed, year=0)
    return st


def ash(r, st):
    from weald.processes import rates
    h, n, q, _ = r.model._elements(st, r.model.live(r.params))
    d, n = np.asarray(rates.stem_dbh(h, q)), np.asarray(n) * (np.asarray(st["tx"]) == r.lib.names.index("ash"))
    return d, n


def count(m, seed):
    t0 = time.time()
    r = make(m, seed)
    st = r.run(range(GROWN), state=sow(r, m, seed), seed=seed)[0]
    d, n = ash(r, st)
    print(f"{m}x{m} seed {seed}: ash followed {n.sum():.0f}, under 5 cm {n[d < 5].sum():.0f}, 5 to 25 cm {n[(d >= 5) & (d <= 25)].sum():.0f}, over 25 cm {n[d > 25].sum():.0f}; "
          f"cells with ash {(n.reshape(m * m, -1).sum(-1) > 0).sum()}; {time.time() - t0:.0f} s")


def look(r, st):
    """Ash alive and spared by trunk size, and ash's share of trunk area."""
    from weald.processes import rates
    d, n = ash(r, st)
    h2, start, *_ = r.cfg.ash_inherit
    ok = np.asarray(st["tol"]) < np.asarray(rates.spared_line(st["ash_a"], h2, start))
    ba = d**2 * np.asarray(st["n"])
    sizes = {"all": d >= 0, "over 5 cm": d >= 5, "over 25 cm": d > 25}
    return {k: [float(n[m].sum()), float(n[m & ok].sum())] for k, m in sizes.items()} | {"trunk share": float((d**2 * n).sum() / ba.sum())}


def run(arms, seeds, m=8):
    from weald.processes import rates
    from weald.processes.rates import DISEASES
    from weald.run.boxes import BOXES
    OUT.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        r0 = make(m, seed)
        grown = r0.run(range(GROWN), state=sow(r0, m, seed), seed=seed)[0]
        for end, inherit in arms:
            t0 = time.time()
            r = make(m, seed, disease=end, mortality=(*BOXES["mortality"], *DISEASES), ash_inherit=inherit)
            st = r.model.draw_tolerance(grown, r.gcell, seed, GROWN)
            row = {"end": end, "inherit": inherit, "seed": seed, "year": {0: look(r, st)}}
            for mark in MARKS:
                at = max(row["year"])
                for a in range(at, mark - BORN_OVER, 20):
                    st = r.run(range(GROWN + a, GROWN + a + 20), state=st, seed=seed)[0]
                    row["year"][a + 20] = look(r, st)
                chance = []
                for y in range(mark - BORN_OVER, mark):
                    was = np.asarray(st["tol"])
                    st = r.run(range(GROWN + y, GROWN + y + 1), state=st, seed=seed)[0]
                    now, k = np.asarray(st["tol"]), min(was.shape[-1], st["n"].shape[-1])
                    new = np.ones(now.shape, bool)
                    new[..., :k] = now[..., :k] != was[..., :k]
                    new &= (np.asarray(st["n"]) > 0) & (np.asarray(st["tx"]) == r.lib.names.index("ash"))
                    line = np.broadcast_to(np.asarray(rates.spared_line(st["ash_a"], *inherit[:2])), new.shape)
                    chance += line[new].tolist()
                row["year"][mark] = look(r, st) | {"born": [len(chance), float(np.mean(chance)) if chance else None]}
            row["seconds"] = time.time() - t0
            name = f"{end}-{'-'.join(map(str, inherit))}-{seed}.json"
            (OUT / name).write_text(json.dumps(row))
            print(name, json.dumps(row["year"][300]), f"{row['seconds']:.0f} s", flush=True)


def table():
    rows = [json.loads(p.read_text()) for p in sorted(OUT.glob("*.json"))]
    print("born: chance of being spared at birth, last 20 years. standing: spared share of ash. trunk: ash's share of trunk area. Mean [lowest, highest seed], %")
    for end, inherit in MAIN + REST:
        got = {r["seed"]: r["year"] for r in rows if r["end"] == end and tuple(r["inherit"]) == inherit}
        base = {r["seed"]: r["year"] for r in rows if r["end"] == end and tuple(r["inherit"]) == (0.0, inherit[1], 0.0, 0.0)}
        if not got:
            continue
        print(f"{end}, h2 {inherit[0]}, start {inherit[1]:.0%}, pollen out {inherit[2]}, seed out {inherit[3]}: {len(got)} seeds; "
              f"lost every spared ash in {sum(any(v['all'][1] == 0 for v in y.values()) for y in got.values())}")
        for mark in map(str, MARKS):
            def say(f, d=1, got=got, mark=mark):
                v = [f(y[mark]) for y in got.values()]
                v = [x for x in v if x is not None]
                return f"{np.mean(v):.{d}f} [{min(v):.{d}f}, {max(v):.{d}f}]" if v else "none"
            more = [100 * (y[mark]["trunk share"] - base[s][mark]["trunk share"]) for s, y in got.items() if s in base]
            print(f"  year {mark}: born {say(lambda y: y['born'][1] and 100 * y['born'][1])}  standing {say(lambda y: 100 * y['all'][1] / y['all'][0] if y['all'][0] else None)}"
                  f"  trunk {say(lambda y: 100 * y['trunk share'])} (less h2 0: {np.mean(more):+.1f} [{min(more):+.1f}, {max(more):+.1f}])"
                  f"  ash {say(lambda y: y['all'][0], 0)}, over 25 cm {say(lambda y: y['over 25 cm'][0], 0)}, spared over 25 cm {say(lambda y: y['over 25 cm'][1], 0)}")


def lag(m=4, seed=1, h2=0.45, start=0.03, years=160):
    """How long weald takes to pass a chosen parent's tolerance to a tree of its own: ripe ash against newborns, by decade."""
    from weald.processes import rates
    from weald.processes.rates import DISEASES
    from weald.run.boxes import BOXES
    r0 = make(m, seed)
    grown = r0.run(range(GROWN), state=sow(r0, m, seed), seed=seed)[0]
    r = make(m, seed, disease="high", mortality=(*BOXES["mortality"], *DISEASES), ash_inherit=(h2, start, 0.0, 0.0))
    st = r.model.draw_tolerance(grown, r.gcell, seed, GROWN)
    t = r.lib.names.index("ash")
    h_mat = float(np.asarray(r.model.live(r.params)["h_mat"])[t])
    print("year | ripe ash | mean a of ripe | spared of ripe | born | mean a born | mean a of the waiting seedlings")
    for y in range(0, years, 10):
        was = np.asarray(st["tol"])
        st = r.run(range(GROWN + y, GROWN + y + 10), state=st, seed=seed)[0]
        n, tx, h, a, tol = (np.asarray(st[k]) for k in ("n", "tx", "h", "ash_a", "tol"))
        is_ash = (n > 0) & (tx == t)
        ripe = is_ash & (h >= h_mat)
        k = min(was.shape[-1], tol.shape[-1])
        new = np.ones(tol.shape, bool)
        new[..., :k] = tol[..., :k] != was[..., :k]
        new &= is_ash
        pool = np.asarray(st["ash_young"]).astype(float)
        pn, pm = pool[..., 0::3, :].sum(), pool[..., 1::3, :].sum()
        line = np.asarray(rates.spared_line(st["ash_a"], h2, start))
        print(f"{y + 10:5d} | {ripe.sum():8d} | {a[ripe].mean():14.2f} | {(tol[ripe] < line[ripe]).mean():14.2f} | {new.sum():4d} |"
              f" {a[new].mean() if new.sum() else float('nan'):11.2f} | {pm / max(pn, 1e-9):30.2f}")


def fingerprint():
    import weald
    from weald.processes.rates import DISEASES
    from weald.run.boxes import BOXES
    print(weald.__file__)
    for end in ("low", "high"):
        r = make(4, 1, disease=end, mortality=(*BOXES["mortality"], *DISEASES))
        st, raw, _ = r.run(range(60), state=sow(r, 4, 1), seed=1)
        whole = hashlib.sha256(np.asarray(raw).tobytes())
        for k in sorted(set(st) & {"n", "h", "tx", "tol", "sdl", "d0", "vig"}):
            whole.update(np.asarray(st[k]).tobytes())
        print(end, whole.hexdigest()[:16], f"ash {ash(r, st)[1].sum():.0f}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["count"]:
        count(int(sys.argv[2]), int(sys.argv[3]))
    elif sys.argv[1:2] == ["run"]:
        run({"main": MAIN, "rest": REST}[sys.argv[2]], [int(s) for s in sys.argv[3:]])
    elif sys.argv[1:2] == ["lag"]:
        lag(*(int(x) for x in sys.argv[2:4]))
    elif sys.argv[1:2] == ["table"]:
        table()
    elif sys.argv[1:2] == ["print"]:
        fingerprint()
    else:
        sys.exit(__doc__)
