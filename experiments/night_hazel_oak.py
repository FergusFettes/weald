"""Building. Which step loses hazel, and which loses oak: one switch at a time (night_hazel_oak.yaml).

WOLD_RAW_PATH set; uv run --with-editable WOLD python experiments/night_hazel_oak.py run STORE LINES OUT GROWN --arm base [--start planted] [--seed 1]
uv run python experiments/night_hazel_oak.py read FOLDER          every run in it: shares, hazel's chain, oak's ladder

Starts: planted is pollen_start.py's wood (climate of 6,000 BP, seed from outside by the pollen's shares); bare is the same 10 km in today's climate, seed from outside in the first century alone.
Arms named ko_ are knock-outs, to see whether a step matters; they mend nothing."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import pollen_start as ps

YOUNG_D = 20.0  # cm; a young oak in ko_oak_slow
RIVALS = ("elm", "ash", "beech")
NONE = 1e-12  # young a m2, for a kind kept out; the model wants more than nought
# arm: settings of the preset changed, settings beside it, and the knock-outs
SPROUT = {"resprout": "stump"}
ARMS = {
    "base": ({}, {}, ()),
    "hazel_stool": (SPROUT | {"sprout_taxa": ("hazel",)}, {"stool_keep": True}, ()),  # any hazel past 1.3 m comes back
    "hazel_stool_age": (SPROUT | {"sprout_taxa": ("hazel",)}, {"stool_keep": True, "sprout_from": "age"}, ()),  # from the width of an open-grown stem of five years
    "all_sprout": (SPROUT, {"stool_keep": True}, ()),
    "ko_hazel_slow": ({}, {}, ("hazel_slow",)),
    "ko_oak_door": ({}, {}, ("oak_door",)),
    "ko_oak_slow": ({}, {}, ("oak_slow",)),
    "ko_oak_ten": ({}, {}, ("oak_ten",)),
    "ko_rivals": ({}, {}, ("rivals",)),
}
PAST = (7.0, 20.0, 40.0)  # cm: trees that grow past these are counted
AGES = (0, 10, 25, 50, 100, 200, 1e9)
SIZES = (0, 2, 5, 10, 20, 1e9)
LIGHTS = (0, 0.02, 0.05, 0.10, 0.20, 1.01)  # the stand's floor light
COVERS = (0, 0.25, 0.5, 0.75, 1.0, 1e9)  # crowns of the other kinds over ground


def parts(name):
    """An arm, or two joined by a plus."""
    change, beside, out = {}, {}, ()
    for n in name.split("+"):
        c, b, k = ARMS[n]
        change, beside, out = change | c, beside | b, out + k
    return change, beside, out


def knock_out(r, names, which):
    """Put the knock-outs into a runner, before its first year."""
    import jax.numpy as jnp

    from weald.core.model import CAUSE_OF
    from weald.processes import rates

    at = {k: names.index(k) for k in ("hazel", "oak", *RIVALS)}
    young = np.array(r.params["young_m2"])
    if "oak_ten" in which:
        young[at["oak"]] *= 10
    if "rivals" in which:
        young[[at[k] for k in RIVALS]] = NONE
    r.params["young_m2"] = jnp.asarray(young)
    if "oak_door" in which:  # no bar of light from acorn to 1.3 m: the door and the seedlings' pace
        was, pace = rates.light_response, rates.seedling_shade
        oak = jnp.arange(len(names)) == at["oak"]
        rates.light_response = lambda light, lc: jnp.where(oak, 1.0, was(light, lc)) if np.shape(lc) == (len(names),) else was(light, lc)
        rates.seedling_shade = lambda light, table: jnp.where(oak, 1.0, pace(light, table))
    for key, kind, below in (("hazel_slow", "hazel", np.inf), ("oak_slow", "oak", YOUNG_D)):
        if key in which:
            tag = f"ko_{key}"
            r.params[tag] = jnp.asarray(np.arange(len(names)) == at[kind], r.params["young_m2"].dtype)
            r.model.mort = [
                (lambda R, drv, p, m=m, tag=tag, below=below: jnp.where((p[tag] > 0) & (drv["dbh"] < below), 0.0, m(R, drv, p))) if CAUSE_OF[c] == "slow" else m
                for c, m in zip(r.cfg.mortality, r.model.mort)
            ]


def assemble(mg, extra, a):
    import britain_square as bs

    from weald.run import boxes as preset

    change, beside, which = parts(a.arm)
    plain = preset.boxes

    def mine(**k):
        cfg, name = plain(**k | {"changes": k["changes"] | change, "observe_entry": True})
        return cfg | {"observe_light": True} | beside, name

    preset.boxes = mine
    try:
        if a.start == "planted":
            total = dict(zip(ps.KINDS, np.array(ps.MIXES["middle"]) / sum(ps.MIXES["middle"])))
            nat, lib, name = ps.assemble(mg, extra, a, total)
        else:
            b = argparse.Namespace(km=10, block=10, period=ps.BLOCK, slots=ps.SLOTS, fit=True, dtype="float32", split=1, seed_years=100, seed=a.seed, arm="sun", sunshine=False, pool=None, far=False, state="compact", frames=a.frames)
            nat, lib, name = bs.assemble(mg, extra, b)
    finally:
        preset.boxes = plain
    knock_out(nat.bl[0].runner, [str(k) for k in lib.names], which)
    return nat, lib, name


class Book(ps.Book):
    """pollen_start's, with each tree's year of entry, and for every kind: deaths by age, size and floor light, entries by floor light, and trees that grow past PAST."""

    def __init__(self, r, weight):
        super().__init__(r, weight)
        self.year, self.light, self.cover = 0, None, None
        self.clear()

    def clear(self):
        T = self.T
        self.tab = dict(dead_age=np.zeros((T, len(AGES))), dead_size=np.zeros((T, len(SIZES) - 1)), dead_light=np.zeros((T, len(LIGHTS) - 1)), new_light=np.zeros((T, len(LIGHTS) - 1)), past=np.zeros((T, len(PAST))), past_new=np.zeros((T, len(PAST))))

    def add(self, st):
        last, born = self.last, getattr(self, "born", None)
        self.year += ps.BLOCK if last is not None else 0
        super().add(st)
        n, tx, d = self.last
        if last is None:
            self.born = np.where(n, -1, 0)  # -1: of the start
            return
        n0, tx0, d0 = last
        if n0.shape[1] < n.shape[1]:
            n0, tx0, d0, born = (np.pad(v, ((0, 0), (0, n.shape[1] - n0.shape[1]))) for v in (n0, tx0, d0, born))
        stays = n & n0 & (tx == tx0) & (d >= d0 - 0.05)
        dead, new = n0 & ~stays, n & ~stays
        self.born = np.where(stays, born, np.where(new, self.year, 0))
        w = np.broadcast_to(self.w[:, None], n.shape)
        age = np.where(born < 0, len(AGES) - 1, np.digitize(self.year - born, AGES[1:-1]))  # the last column: trees of the start
        light = np.broadcast_to(np.digitize(self.light, LIGHTS[1:-1])[:, None], n.shape)
        for k, t, on, v in (("dead_age", tx0, dead, age), ("dead_size", tx0, dead, np.digitize(d0, SIZES[1:-1])), ("dead_light", tx0, dead, light), ("new_light", tx, new, light)):
            np.add.at(self.tab[k], (t[on], v[on]), w[on])
        for i, p in enumerate(PAST):
            over = stays & (d0 < p) & (d >= p)
            self.tab["past"][:, i] += self.by(tx, np.ones_like(d), over)
            self.tab["past_new"][:, i] += self.by(tx, np.ones_like(d), over & (self.born >= 0))

    def told(self):
        out = super().told() | {k: v.copy() for k, v in self.tab.items()}
        n, tx, d = self.last
        out["new_ba"] = self.by(tx, self.area(d), n & (self.born >= 0))  # trunk of trees that came in during the run
        if self.cover is not None:  # each kind's crown, trees and trunk by the crowns of the others over it
            T = self.T
            ca, ground = self.cover  # (stands, T), (stands,)
            others = np.digitize((ca.sum(1, keepdims=True) - ca) / ground[:, None], COVERS[1:-1])
            out["under_ca"], out["under_ground"] = np.zeros((T, len(COVERS) - 1)), np.zeros((T, len(COVERS) - 1))
            for t in range(T):
                out["under_ca"][t] = np.bincount(others[:, t], ca[:, t], len(COVERS) - 1)
                out["under_ground"][t] = np.bincount(others[:, t], ground, len(COVERS) - 1)
        self.clear()
        return out


def plant(a, mg, nat, seed):
    """pollen_start's start: the woods of one kind, mixed by chance; as its `run` does it."""
    from weald.run.national import compact_get

    r = nat.bl[0].runner
    woods, cover = [], []
    for k in ps.KINDS:
        z = np.load(Path(a.grown) / f"{k}_300.npz")
        cover.append(z["cover"])
        woods.append({f: z[f] for f in z.files if f not in ("cover", "name")})
    wide = max(w["n"].shape[1] for w in woods)
    woods = [{f: np.pad(v, ((0, 0), (0, wide - v.shape[1]))) if v.ndim == 2 and v.shape == w["n"].shape else v for f, v in w.items()} for w in woods]
    st = {k: np.array(v) for k, v in r.init_state(0, slots=64).items()}
    on = (st["frac"] > 0) & (np.asarray(r.model.treeless) == 0)
    classes = np.broadcast_to([c.name for c in mg.classes], on.shape)[on]
    cover = np.stack(cover, -1).astype(float)
    made = ps.compose(woods, ps.kept_chance(ps.start_shares("middle", classes, cover > ps.LIVES), cover), np.random.default_rng([seed, 6000]))
    if "rivals" in parts(a.arm)[2]:  # their waiting seedlings too, or they come in for some years yet
        made["sdl"] = made["sdl"].copy()
        made["sdl"][:, [list(r.lib.names).index(k) for k in RIVALS]] = 0
    full = {}
    for k, v in made.items():
        full[k] = np.zeros((*on.shape, *v.shape[1:]), v.dtype) if k not in st or st[k].shape[3:] != v.shape[1:] else st[k].astype(v.dtype)
        full[k][on] = v
    nat.bl[0].state = compact_get(full)
    return on


def run(a):
    from weald.core.model import CAUSES, ENTRY, RAW

    t0 = time.perf_counter()
    a.climate = "then" if a.start == "planted" else "today"
    mg, extra = ps.ground(a)
    nat, lib, name = assemble(mg, extra, a)
    r, out = nat.bl[0].runner, Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.start == "planted":
        on = plant(a, mg, nat, a.seed)
    else:
        from weald.run.national import compact_get

        st = {k: np.array(v) for k, v in r.init_state(0, slots=64).items()}
        on = (st["frac"] > 0) & (np.asarray(r.model.treeless) == 0)
        nat.bl[0].state = compact_get(st)
    area = np.nan_to_num(np.asarray(mg.forcing(range(1))["site_fraction"][0]))[on] * mg.grid.cell_m**2
    book, told = Book(r, area / float(r.cfg.patch_m2)), {}
    flow = ("recruits", "due", *ENTRY, *CAUSES)
    flows, stock = np.zeros((len(flow), len(lib.names))), {}
    book.add(ps.rows(nat)[0])
    told[0] = book.told()
    step = r.run

    def watched(yrs, **kw):  # raw: the chunk's mean year, then its last
        s, raw, ar = step(yrs, **kw)
        v = np.asarray(raw)
        assert len(v) == 2, v.shape
        flows[:] += len(yrs) * np.stack([v[0][..., RAW.index(k)].sum((0, 1, 2)) for k in flow])
        end, ground = v[1][on], np.asarray(ar)[-1][on]
        book.light = end[:, 0, RAW.index("floor")] / ground
        book.cover = end[..., RAW.index("ca")], ground
        stock.update(lit=end[..., RAW.index("lit")].sum(0), ca=end[..., RAW.index("ca")].sum(0), floor=float((book.light * ground).sum() / ground.sum()))
        return s, raw, ar

    r.run = watched

    def on_frame(y, fr):
        book.add(ps.rows(nat)[0])
        if y % 100 == 0:
            told[y] = book.told() | {"flows": flows.copy(), "by_square": fr["ca"].copy()} | {k: np.copy(v) for k, v in stock.items()}
            flows[:] = 0
            np.savez_compressed(out / "book.npz", years=sorted(told), taxa=list(lib.names), flow=flow, name=name, args=json.dumps({k: str(v) for k, v in vars(a).items()}), **{f"{k}_{t}": v for t, b in told.items() for k, v in b.items()})
            s = told[y]["ca"] / told[y]["ca"].sum()
            print(f"year {y}, {time.perf_counter() - t0:.0f} s, full {nat.stands_full:.4f}: " + ", ".join(f"{lib.names[i]} {100 * s[i]:.1f}" for i in np.argsort(-s)[:7]), flush=True)

    nat.run(range(a.years), ps.BLOCK, on_frame)


def read(folder):
    runs = {}
    for p in sorted(Path(folder).glob("*/book.npz")):
        z = np.load(p)
        g = json.loads(str(z["args"]))
        runs.setdefault((g["start"], g["arm"]), []).append((int(g["seed"]), z))
    order = [s for s in ("planted", "bare")], list(ARMS)
    keys = sorted(runs, key=lambda k: (order[0].index(k[0]), order[1].index(k[1]) if k[1] in order[1] else 99))
    for k in keys:
        runs[k].sort(key=lambda q: q[0])
    names = [str(t) for t in runs[keys[0]][0][1]["taxa"]]
    show = ["hazel", "oak", "lime", "elm", "ash", "beech", "alder", "birch", "pine"]
    at = {k: names.index(k) for k in names}
    slash = lambda v, f="{:.1f}": " ".join(f.format(x) for x in v)  # noqa: E731
    for word, get in (("crown", lambda z, y: z[f"ca_{y}"]), ("trunk", lambda z, y: z[f"size_{y}"].sum(0))):
        for y in (100, 300, 600, 1000, 2000):
            print(f"\n{word}, % at year {y}, each seed\n{'':28s}" + "".join(f"{k:>16s}" for k in show) + ("   trunk m2/ha" if word == "trunk" else ""))
            for k in keys:
                zs = [z for _, z in runs[k] if f"ca_{y}" in z.files]
                if zs:
                    print(f"{k[0] + ' ' + k[1]:28s}" + "".join(f"{slash([100 * get(z, y)[at[t]] / get(z, y).sum() for z in zs]):>16s}" for t in show) + ("   " + slash([get(z, y).sum() / 1e4 for z in zs]) if word == "trunk" else ""))
    for kind in ("hazel", "oak"):
        i = at[kind]
        print(f"\n{kind}'s chain, a hectare a year, mean of the seeds: seed landed a m2, young it would make, after the light, after the fit; recruits past 1.3 m; past 7, 20 and 40 cm (of those born in the run); died; trunk m2/ha and the part born in the run")
        for k in keys:
            zs = [z for _, z in runs[k]]
            flow = [str(f) for f in zs[0]["flow"]]
            for a, b in ((0, 300), (300, 1000), (1000, 2000)):
                if f"ca_{b}" not in zs[0].files:
                    continue
                ys, per = range(a + 100, b + 1, 100), (b - a) * 1e4 * len(zs)
                f = {q: sum(z[f"flows_{y}"][flow.index(q), i] for z in zs for y in ys) / per for q in ("e_seed", "e_offer", "e_light", "e_fit", "recruits")}
                past = sum(z[f"past_new_{y}"][i] for z in zs for y in ys) / per
                died = sum(z[f"dead_trees_{y}"][i] for z in zs for y in ys) / per
                print(f"  {k[0] + ' ' + k[1]:28s} {a:>4}-{b:<5} seed {f['e_seed'] / 1e4:9.3g} young {f['e_offer']:8.2f} light {f['e_light']:8.2f} fit {f['e_fit']:8.2f} | 1.3 m {f['recruits']:8.2f} | " + " ".join(f"{v:7.3f}" for v in past)
                      + f" | died {died:8.2f} | trunk {slash([z[f'size_{b}'][:, i].sum() / 1e4 for z in zs])}, new {slash([z[f'new_ba_{b}'][i] / 1e4 for z in zs])}")
    i = at["hazel"]
    print("\nhazel: deaths by age (0-10, 10-25, 25-50, 50-100, 100-200, 200+, of the start), size (to 2, 5, 10, 20 cm, over) and floor light (to 2, 5, 10, 20 %, over), %, years 0-300 | its entries by floor light | crown's mean light at 300 | its crown over ground, %, where the others' crowns cover under 25, 50, 75, 100 % and more, and that ground's share, at 300 and 600")
    for k in keys:
        zs = [z for _, z in runs[k]]
        pc = lambda q: slash(100 * q / max(q.sum(), 1e-9), "{:.0f}")  # noqa: E731
        tab = {q: sum(z[f"{q}_{y}"][i] for z in zs for y in (100, 200, 300)) for q in ("dead_age", "dead_size", "dead_light", "new_light")}
        print(f"  {k[0] + ' ' + k[1]:28s} {pc(tab['dead_age'])} | {pc(tab['dead_size'])} | {pc(tab['dead_light'])} | {pc(tab['new_light'])} | {np.mean([z['lit_300'][i] / max(z['ca_300'][i], 1e-9) for z in zs]):.2f} | "
              + " ; ".join(" ".join(f"{100 * sum(z[f'under_ca_{y}'][i, j] for z in zs) / max(sum(z[f'under_ground_{y}'][i, j] for z in zs), 1e-9):.1f}({100 * sum(z[f'under_ground_{y}'][i, j] for z in zs) / sum(z[f'under_ground_{y}'][i].sum() for z in zs):.0f})" for j in range(len(COVERS) - 1)) for y in (300, 600)))


def main():
    if sys.argv[1] == "read":
        return read(sys.argv[2])
    p = argparse.ArgumentParser()
    for k in ("store", "lines", "out", "grown"):
        p.add_argument(k)
    p.add_argument("--arm", default="base")
    p.add_argument("--start", choices=("planted", "bare"), default="planted")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--years", type=int, default=2000)
    p.add_argument("--frames", type=int, nargs="+", default=[2000])
    run(p.parse_args(sys.argv[2:]))


if __name__ == "__main__":
    main()
