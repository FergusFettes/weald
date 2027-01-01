"""Building. A 10 km square of Dorset that starts as the pollen says it stood at 6,000 BP: do today's rules hold the mixture? (pollen_start.yaml)

uv run python experiments/pollen_start.py shares POLLEN_ENGLAND.csv
WOLD_RAW_PATH set; uv run --with-editable WOLD python experiments/pollen_start.py grow STORE LINES OUT KIND            one kind alone, for its trees
WOLD_RAW_PATH set; uv run --with-editable WOLD python experiments/pollen_start.py run STORE LINES OUT GROWN [--mix middle] [--climate then] [--outside shares] [--age 300] [--seed 1]
uv run python experiments/pollen_start.py read OUT ...
uv run python experiments/pollen_start.py why OUT ...            trunk grown, died and come in by kind, and what the trees died of"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
BP, BLOCK, SLOTS = 6000, 5, 6144
SITES = ("Cranes Moor", "Hive Garn Bottom", "Rakes Brakes Bottom", "Church Moor", "The Noads Bog")  # the New Forest, 44 to 65 km east; bogs on acid ground
# Pollen shed for each unit of cover against grass: least, middle, most. Middle Githumbi et al. 2022, range Mazier 2012, Wieczorek 2020, Bunting 2005, as landsim's priors/pollen.yaml
SHED = {"birch": (3.0, 5.1, 8.0), "pine": (5.0, 6.1, 16.0), "hazel": (1.0, 1.7, 2.0), "oak": (2.4, 4.5, 7.6), "elm": (0.8, 1.27, 2.0), "alder": (8.5, 9.1, 13.6),
        "lime": (0.8, 1.2, 1.2), "ash": (0.7, 1.0, 3.0), "beech": (2.4, 3.4, 5.9), "willow": (0.4, 1.2, 1.8)}
KINDS = tuple(SHED)
# Shares of tree cover, %, by `shares`: each kind's pollen over what it sheds, each site once, 6,500 to 5,500 BP. The ends: oak shedding least and all others most, and the other way
MIXES = {"middle": (2.1, 0.3, 40.1, 18.6, 5.5, 20.1, 8.3, 3.0, 0.1, 2.0), "most_oak": (1.4, 0.1, 34.7, 35.4, 3.6, 14.0, 8.4, 1.0, 0.1, 1.4), "least_oak": (2.6, 0.3, 49.6, 8.1, 6.3, 16.2, 9.2, 3.2, 0.1, 4.4)}
WET, SWAMP, WET_SHARE = ("riverbank", "floodplain"), ("alder", "willow"), 0.75  # a guess: alder and willow stand on wet ground alone and have three quarters of it
LIVES = 0.05  # crown over ground a kind must reach alone on a stand to be planted there
EDGES = (0, 7, 20, 40, 60, 1e9)  # cm


def shares(path):
    by = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["site"] in SITES and r["from_bp"] in ("6500", "6000"):
                s = by.setdefault(r["site"], dict.fromkeys(KINDS, 0.0))
                for k in KINDS:
                    s[k] += float(r[k])
    assert len(by) == len(SITES)
    for name, pick in {"middle": lambda k: 1, "most_oak": lambda k: 0 if k == "oak" else 2, "least_oak": lambda k: 2 if k == "oak" else 0}.items():
        each = []
        for s in by.values():
            v = np.array([s[k] / SHED[k][pick(k)] for k in KINDS])
            each.append(v / v.sum())
        print(name, dict(zip(KINDS, (100 * np.mean(each, 0)).round(1).tolist())), "told:", bool(np.allclose(100 * np.mean(each, 0), MIXES[name], atol=0.051)))


def start_shares(mix, classes, grown):
    """(classes, kinds): the share of crown each kind is to have; `grown` (classes..., kinds) says where a kind lives alone."""
    s = np.array(MIXES[mix], float)
    swamp = np.array([k in SWAMP for k in KINDS])
    dry, wet = np.where(swamp, 0, s), np.where(swamp, s, 0)
    dry, wet = dry / dry.sum(), wet / wet.sum()
    by = np.array([WET_SHARE * wet + (1 - WET_SHARE) * dry if c in WET else dry for c in classes])
    s = np.where(grown, by, 0.0)
    return s / np.maximum(s.sum(-1, keepdims=True), 1e-12)


def kept_chance(share, cover):
    """Chance for a tree of each kind's own wood to stand in the mixed one: crown comes out by `share`, and the woods' parts of the ground sum to one."""
    p = np.divide(share, cover, out=np.zeros_like(share), where=share > 0)
    return p / np.maximum(p.sum(-1, keepdims=True), 1e-12)


def compose(woods, chance, rng):
    """One state from the kinds' own: fields of trees (stands, places) joined tree by tree, the seedling bank by the same chance, the rest as the first wood has it.
    woods: [{field: (stands, ...)}] in the order of chance's last axis."""
    trees = [k for k, v in woods[0].items() if v.ndim == 2 and v.shape == woods[0]["n"].shape]
    keep = [(w["n"] > 0) & (rng.random(w["n"].shape) < chance[:, [i]]) for i, w in enumerate(woods)]
    keep = np.concatenate(keep, 1)
    order = np.argsort(~keep, 1, kind="stable")[:, : max(int(keep.sum(1).max()), 1)]
    on = np.take_along_axis(keep, order, 1)
    out = {k: np.where(on, np.take_along_axis(np.concatenate([w[k] for w in woods], 1), order, 1), 0).astype(woods[0][k].dtype) for k in trees}
    if "sdl" in woods[0]:
        out["sdl"] = sum(w["sdl"] * chance[:, i].reshape(-1, *[1] * (w["sdl"].ndim - 1)) for i, w in enumerate(woods)).astype(woods[0]["sdl"].dtype)
    return woods[0] | out


def ground(a):
    import wold
    from lake_district_sun import WORRELL_ZONE
    from sun_boxes import today
    from wold.exchange import Dealt, aged
    from wold.sources import Raw

    from weald.processes import rates

    x, y = (375000, 105000)
    box, raw = (x - 5000, y - 5000, x + 5000, y + 5000), Raw.default(download=False)
    first = wold.MapGround(a.store, box, rivers=Path(a.lines), evaporation="warmth")
    if a.climate == "then":
        base = aged(a.store, box, first.at, BP, raw, model="hadcm3_fine", evaporation="sun", peat_evaporation="warmth")
    else:
        base = today(a.store, raw, first.squares, "sun")
    v = base(0)
    print(f"climate {a.climate}: warmth {v['tas'].mean():.2f} C (January {v['tas'][:, 0].mean():.1f}, July {v['tas'][:, 6].mean():.1f}), rain {v['pr'].sum(1).mean():.0f}, evaporation {v['pet'].sum(1).mean():.0f} mm", flush=True)
    weather = Dealt(raw, *first.squares, first.fields["dtr"], base, a.years + BLOCK, seed=a.seed)
    mg = wold.MapGround(a.store, box, rivers=Path(a.lines), block=BLOCK, weather=weather, storms=a.seed, water_steps=4)
    f = wold.store.fetch(box, "open", a.store).fields
    elev, aspect = np.nan_to_num(f["elevation"].astype(float)), np.nan_to_num(f["aspect"].astype(float))
    return mg, {"dams": 16.0 + (elev - 400.0) / 100.0, "gyc_share": rates.worrell_share(elev, 30.0, aspect, 0.0, WORRELL_ZONE)}


def assemble(mg, extra, a, scale):
    """Today's preset on one block; `scale` by kind, on the twentieth of its crop that comes from outside each year."""
    import britain_square as bs

    b = SimpleNamespace(km=10, block=10, period=BLOCK, slots=SLOTS, fit=True, dtype="float32", split=1, seed_years=None, seed=a.seed, arm="sun", sunshine=False, pool=None, far=False, state="compact", frames=a.frames)
    nat, lib, name = bs.assemble(mg, extra, b)
    g = nat.bl[0].runner.ground
    g.crop = g.crop * np.array([scale.get(str(k), 0.0) for k in lib.names])
    return nat, lib, name


def rows(nat):
    """The state of the stands on trees' ground, {field: (stands, ...)}, and which stands."""
    from weald.run.national import unpack

    st = unpack(nat.bl[0].state)
    on = (st["frac"] > 0) & (np.asarray(nat.bl[0].runner.model.treeless) == 0)
    return {k: np.asarray(v)[on] for k, v in st.items()}, on


def grow(a):
    mg, extra = ground(a)
    nat, _, name = assemble(mg, extra, a, {a.kind: 1.0})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    r = nat.bl[0].runner

    def on_frame(y, fr):
        if y in a.frames:
            st, _ = rows(nat)
            m = int(np.flatnonzero((st["n"] > 0).any(0)).max(initial=0)) + 1
            wide = st["n"].shape
            st = {k: v[:, :m] if v.ndim == 2 and v.shape == wide else v for k, v in st.items()}
            i = list(r.lib.names).index(a.kind)
            on = rows(nat)[1]
            cover = r.stands["stand_ca"][on][:, i] / r.stands["stand_area"][on]
            np.savez(out / f"{a.kind}_{y}.npz", cover=cover, name=name, **st)
            print(f"{a.kind} {y}: {(st['n'] > 0).sum(1).mean():.0f} trees a stand, crown over ground {np.median(cover):.2f}", flush=True)

    nat.run(range(a.years), BLOCK, on_frame)


class Book:
    """Trunk area by kind: what the living grew, what died, what came in, and how much of the start still stands; each tree followed by its place, period by period."""

    def __init__(self, r, weight):
        self.h_max, self.T, self.w, self.last = np.asarray(r.model.params0["h_max"]), len(r.lib.names), weight, None
        self.sum = np.zeros((3, self.T))  # grown, died, came
        self.count = np.zeros((2, self.T))

    def add(self, st):
        from weald.processes import rates

        n, tx = st["n"] > 0, st["tx"].astype(int)
        d = np.where(n, np.asarray(rates.dbh(st["h"], self.h_max[tx])) + st["d0"], 0.0)
        now = (n, tx, d)
        if self.last is None:
            self.first = n.copy()
        else:
            n0, tx0, d0 = self.last
            if n0.shape[1] < n.shape[1]:
                n0, tx0, d0, self.first = (np.pad(v, ((0, 0), (0, n.shape[1] - n0.shape[1]))) for v in (n0, tx0, d0, self.first))
            stays = n & n0 & (tx == tx0) & (d >= d0 - 0.05)
            self.sum += [self.by(tx, self.area(d) - self.area(d0), stays), self.by(tx0, self.area(d0), n0 & ~stays), self.by(tx, self.area(d), n & ~stays)]
            self.count += [self.by(tx0, np.ones_like(d), n0 & ~stays), self.by(tx, np.ones_like(d), n & ~stays)]
            self.first &= stays
        self.last = now

    def area(self, d):
        return np.pi * d**2 / 4e4

    def by(self, tx, v, on):
        return np.bincount(tx[on], (v * self.w[:, None])[on], self.T)

    def told(self):
        n, tx, d = self.last
        size = np.stack([self.by(tx, self.area(d), n & (d >= lo) & (d < hi)) for lo, hi in zip(EDGES, EDGES[1:])])
        out = dict(grown=self.sum[0], died=self.sum[1], came=self.sum[2], dead_trees=self.count[0], new_trees=self.count[1], start_left=self.by(tx, self.area(d), self.first), size=size)
        self.sum, self.count = np.zeros_like(self.sum), np.zeros_like(self.count)
        return out


def run(a):
    from weald.core.model import CAUSES, RAW
    from weald.run.national import compact_get

    t0 = time.perf_counter()
    mg, extra = ground(a)
    total = dict(zip(KINDS, np.array(MIXES[a.mix]) / sum(MIXES[a.mix])))
    nat, lib, name = assemble(mg, extra, a, total if a.outside == "shares" else {})
    r, out = nat.bl[0].runner, Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    woods, cover = [], []
    for k in KINDS:
        z = np.load(Path(a.grown) / f"{k}_{a.age}.npz")
        cover.append(z["cover"])
        woods.append({f: z[f] for f in z.files if f not in ("cover", "name")})
    wide = max(w["n"].shape[1] for w in woods)
    shape = [w["n"].shape for w in woods]
    woods = [{f: np.pad(v, ((0, 0), (0, wide - v.shape[1]))) if v.ndim == 2 and v.shape == s else v for f, v in w.items()} for w, s in zip(woods, shape)]
    st = {k: np.array(v) for k, v in r.init_state(0, slots=64).items()}
    on = (st["frac"] > 0) & (np.asarray(r.model.treeless) == 0)
    classes = np.broadcast_to([c.name for c in mg.classes], on.shape)[on]
    cover = np.stack(cover, -1).astype(float)
    share = start_shares(a.mix, classes, cover > LIVES)
    made = compose(woods, kept_chance(share, cover), np.random.default_rng([a.seed, 6000]))
    assert np.allclose(made["frac"], st["frac"][on])
    full = {}
    for k, v in made.items():
        full[k] = np.zeros((*on.shape, *v.shape[1:]), v.dtype) if k not in st or st[k].shape[3:] != v.shape[1:] else st[k].astype(v.dtype)
        full[k][on] = v
    nat.bl[0].state = compact_get({k: np.asarray(v) for k, v in full.items()})
    area = np.nan_to_num(np.asarray(mg.forcing(range(1))["site_fraction"][0]))[on] * mg.grid.cell_m**2
    book, told, lost = Book(r, area / float(r.cfg.patch_m2)), {}, np.zeros((len(CAUSES) + 1, len(lib.names)))
    book.add(rows(nat)[0])
    told[0] = book.told() | {"lost": lost}
    step = r.run

    def watched(yrs, **kw):
        s, raw, ar = step(yrs, **kw)
        v = np.asarray(raw)
        lost[:] += np.stack([v[..., RAW.index(k)].sum((0, 1, 2, 3)) for k in (*CAUSES, "recruits")])
        return s, raw, ar

    r.run = watched

    def on_frame(y, fr):
        book.add(rows(nat)[0])
        if y % 100 == 0:
            told[y] = book.told() | {"lost": lost.copy()}
            lost[:] = 0
            told[y]["ca"] = fr["ca"].sum((0, 1))
            told[y]["by_square"] = fr["ca"].copy()
            if y in r_frames:
                told[y]["stand_ca"], told[y]["stand_ba"] = r.stands["stand_ca"].copy(), r.stands["stand_ba"].copy()
            np.savez_compressed(out / "book.npz", years=sorted(told), taxa=list(lib.names), classes=[c.name for c in mg.classes], causes=CAUSES, name=name, args=json.dumps({k: str(v) for k, v in vars(a).items()}),
                                **{f"{k}_{t}": v for t, b in told.items() for k, v in b.items()})
            print(f"year {y}, {time.perf_counter() - t0:.0f} s, full {nat.stands_full:.4f}: " + ", ".join(f"{lib.names[i]} {100 * v:.1f}" for i, v in sorted(enumerate(told[y]["ca"] / told[y]["ca"].sum()), key=lambda q: -q[1])[:7]), flush=True)

    r_frames = a.frames
    nat.run(range(a.years), BLOCK, on_frame)


def main():
    if sys.argv[1] == "shares":
        return shares(sys.argv[2])
    if sys.argv[1] in ("read", "why"):
        return {"read": read, "why": why}[sys.argv[1]](sys.argv[2:])
    p = argparse.ArgumentParser()
    for k in ("store", "lines", "out", "kind" if sys.argv[1] == "grow" else "grown"):
        p.add_argument(k)
    p.add_argument("--mix", choices=tuple(MIXES), default="middle")
    p.add_argument("--climate", choices=("then", "today"), default="then")
    p.add_argument("--outside", choices=("shares", "none"), default="shares")
    p.add_argument("--age", type=int, default=300)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--years", type=int, default=300 if sys.argv[1] == "grow" else 2000)
    p.add_argument("--frames", type=int, nargs="+", default=[150, 300] if sys.argv[1] == "grow" else [100, 300, 600, 1000, 2000])
    {"grow": grow, "run": run}[sys.argv[1]](p.parse_args(sys.argv[2:]))


def read(folders):
    for o in folders:
        z = np.load(Path(o) / "book.npz")
        names, years = [str(t) for t in z["taxa"]], [int(y) for y in z["years"]]
        show = [names.index(k) for k in KINDS]
        ba = {y: z[f"size_{y}"].sum(0) for y in years}
        print(f"{o} {z['name']}\n  {'year':>5} " + " ".join(f"{k:>6}" for k in KINDS) + "  other   m2/ha")
        for y in [y for y in (0, 100, 300, 600, 1000, 1500, 2000) if y in years]:
            for word, v in ((("crown", z[f"ca_{y}"]),) if y else ()) + (("trunk", ba[y]),):
                s = 100 * v / v.sum()
                print(f"  {y:>5} " + " ".join(f"{s[i]:6.1f}" for i in show) + f" {100 - s[show].sum():6.1f}  {word}" + (f" {v.sum() / 1e4:.1f}" if word == "trunk" else ""))
            if y:
                c = z[f"by_square_{y}"]
                c = c[c.sum(-1) > 0]
                c = c / c.sum(-1, keepdims=True)
                print(f"        leader {np.median(c.max(1)):.2f} of a square's crown; kinds at 5 % or more {(c >= .05).sum(1).mean():.1f}; of the start's trunk {100 * z[f'start_left_{y}'].sum() / ba[0].sum():.0f} % still stands or grew on")


def why(folders, spans=((0, 100), (100, 300), (300, 600), (600, 1000), (1000, 2000))):
    """`lost` has two years in five, the first and last of a period, so only its shares are told."""
    for o in folders:
        z = np.load(Path(o) / "book.npz")
        names, years, causes = [str(t) for t in z["taxa"]], [int(y) for y in z["years"]], [str(c) for c in z["causes"]]
        print(f"{o}: m2/ha of trunk; of the trees over 20 cm at the end, the share of trunk; deaths by cause, % of trees")
        for a, b in spans:
            if b not in years:
                continue
            took = [y for y in years if a < y <= b]
            g, d, c, lost = (sum(z[f"{k}_{y}"] for y in took) for k in ("grown", "died", "came", "lost"))
            was, now = z[f"size_{a}"].sum(0), z[f"size_{b}"]
            print(f"  {a} to {b}")
            for k in KINDS:
                i = names.index(k)
                if max(was[i], now[:, i].sum()) < 2e3:
                    continue
                died = lost[:-1, i]
                of = ", ".join(f"{q} {100 * v / died.sum():.0f}" for q, v in zip(causes, died) if v > 0.02 * died.sum())
                print(f"    {k:7s} {was[i] / 1e4:5.1f} + grown {g[i] / 1e4:5.1f} - died {d[i] / 1e4:5.1f} + came {c[i] / 1e4:4.1f} = {now[:, i].sum() / 1e4:5.1f}; over 20 cm {100 * now[2:, i].sum() / max(now[:, i].sum(), 1e-9):3.0f} %; "
                      f"of the start {100 * z[f'start_left_{b}'][i] / max(z['size_0'].sum(0)[i], 1e-9):3.0f} %; {of}")


if __name__ == "__main__":
    main()
