"""Building. Arran on 100 m cells and today's box preset, on peat grown by the cell or laid from kilometre squares (arran_fine_peat.yaml).

WOLD_RAW_PATH set, WOLD_OUT wold's out folder; uv run --with-editable WOLD python experiments/arran_fine_peat.py
  handed PEAT [PEAT ...]                 what the blocks hand weald at five dates: lines, bog against the file, soil and water
  piece PEAT                             the 5 km windows with both bog and dry ground, best first
  run OUT --peat PEAT --start BP --years N [--box W S E N] [--block 50] ...
  lines OUT/frame_*.npz                  the share of the wood's borders on kilometre lines
  deep FRAME [FRAME ...]                 trees on bog over deep water, against the rest of the bog
  blocks OUT/frame_*.npz                 what fit_slots saves by the size of a block
  picture OUT.png FRAME [FRAME ...]
PEAT: new | usual | old | none. OUT is a folder: clock.json and a frame at each year of --frames."""

import argparse
import json
import os
import resource
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from britain_square import Part

ISLE, FIRST = (185_000, 619_000, 207_000, 653_000), 11_700
STORE, CELLS, INPUTS = "gb-a1ade48-coast/natural", "arran/ground-100m-coast", "peat-nation-a1ade48-coast/in-sea-open.npz"
LINES = "rivers/britain-recorded-3f8ee24f.npz"
PEAT = {"new": "bogs-in-parts-by-cell-a1ade48-coast/arran.npz", "usual": "peat-usual-by-cell-a1ade48-coast/arran.npz", "old": "bogs-in-parts-a1ade48-coast/arran-ring-warmth.npz"}
SEED = Path("~/tmp/arran/a100/pollen-share-100.npz").expanduser()  # the old run's, from wold/out/arran/mainland-pollen.csv
AIR = "hadcm3_fine"  # the old run's
TREED = 0.1  # crown over ground, as the viewer's leading tree
COLOURS = {"birch": "#b9c56a", "pine": "#1f5a4c", "hazel": "#b08a45", "oak": "#6d7d2a", "elm": "#5c9a4a", "alder": "#3f6f8f", "lime": "#97c955", "ash": "#b3c29a", "beech": "#b85f3a",
           "yew": "#17392f", "willow": "#7db3a6", "holly": "#1c7d4a", "juniper": "#5f6aa0", "aspen": "#d9bb4e"}  # palimpsest's models/trees.py
OTHER = "#888888"  # a kind the viewer has no colour for
FEW = "#e8e5dd"  # its "Few trees"


def out():
    return Path(os.environ["WOLD_OUT"])


class Shared:
    """FineGround for a run in blocks: a period is worked once for the whole window and cut for each block; the crowns go back when every block has lived it. As bench_box/wold_national.py has it."""

    def __init__(self, fine):
        self.fine, self.years, self.crowns = fine, {}, {}

    def __getattr__(self, k):
        return getattr(self.__dict__["fine"], k)

    def back(self):
        for y, v in sorted(self.crowns.items()):
            self.fine.accept(y, {"crown_cover": v})
        self.crowns = {}

    def forcing(self, years, part=(...,)):
        key = (years.start, years.stop)
        if key not in self.years:
            if self.crowns and years.start > max(self.crowns):
                self.back()
            self.years = {k: v for k, v in self.years.items() if k[1] > years.start} | {key: self.fine.forcing(years)}
        return {k: v[(slice(None), *part)] for k, v in self.years[key].items()}

    def accept(self, year, fields, part):
        cc = np.asarray(fields["crown_cover"])
        self.crowns.setdefault(year, np.full((*self.grid.shape, cc.shape[-1]), np.nan, "f4"))[part] = cc

    def save(self, path, year):
        self.back()
        self.fine.save(path, year)


class Mainland:
    """Seed blown to Arran from the mainland of its pollen: near, seeds a m2 a year, and far, seeds a cell a year; by century, on the cells of `box`."""

    def __init__(self, path, names, box, start, cell_m=100):
        with np.load(path) as z:
            if float(z["cell_m"]) != cell_m or z["seed"].shape[1:3] != tuple((ISLE[3 - i] - ISLE[1 - i]) // cell_m for i in (0, 1)):
                raise ValueError(f"{path} is not on Arran's cells of {cell_m} m")
            taxa, cut = [str(t) for t in z["taxa"]], (slice(None), slice((ISLE[3] - box[3]) // cell_m, (ISLE[3] - box[1]) // cell_m), slice((box[0] - ISLE[0]) // cell_m, (box[2] - ISLE[0]) // cell_m))
            if lost := sorted(set(taxa) - set(names)):
                raise ValueError(f"the seed file has {lost}, which the run has not")
            self.bp, self.start, got = np.asarray(z["bp"]), start, {k: z[k][cut] for k in ("seed", "far")}
        self.near, self.far = (np.stack([v[..., taxa.index(t)] if t in taxa else np.zeros(v.shape[:3], "f4") for t in names], -1) for v in (got["seed"], got["far"]))

    def at(self, year):
        """The record at or before this year."""
        j = np.searchsorted(-self.bp, -(self.start - year), side="right") - 1
        if j < 0:
            raise ValueError(f"no mainland seed for {self.start - year} BP")
        return j

    def there(self):
        """The kinds that send Arran any seed in the run's first year."""
        j = self.at(0)
        return (self.near[j] + self.far[j]).any((0, 1))


class Isle(Part):
    """A block of Arran: full-woods' Part with the mainland's near seed on top."""

    mainland = None

    def forcing(self, years):
        f = super().forcing(years)
        f["seed_in"] = f["seed_in"] + np.stack([self.mainland.near[self.mainland.at(y)][self.part] for y in years])
        return f


def ground(peat, start, years, box=ISLE, period=5, steps=4, seed=1):
    """FineGround with the century's air, shore and bog; drought by the sun's evaporation, the bogs on the warmth's they were grown by."""
    from wold.exchange import Dealt, MapGround, aged
    from wold.finer import FORESHORE, FineGround
    from wold.history.coast import coast
    from wold.history.grown import Grown
    from wold.sources import Raw
    from wold.store import fetch, load_manifest

    o, raw = out(), Raw.default(download=False)
    store, cells, air = o / STORE, o / CELLS, {"model": AIR, "evaporation": "sun"}
    bare = MapGround(store, box, evaporation="warmth")  # for its squares and daily range alone
    grown = Grown.read(o / INPUTS, o / PEAT["new" if peat == "none" else peat], *bare.squares, start)  # no `bare`: a square without peat in the file is an error
    if (grown.cells is None) != (peat == "old"):
        raise ValueError(f"{PEAT[peat]}: bog by the cell is {'missing' if grown.cells is None else 'there'}")
    if peat == "none":
        grown = replace(grown, bog=grown.bog * 0, cells=None)
    weather = Dealt(raw, *bare.squares, bare.fields["dtr"], aged(store, box, bare.at, start, peat_evaporation="warmth", **air), years + period, seed=seed)
    f, m = fetch(box, "open", cells).fields, load_manifest(cells, "open")
    dry = [not c["treeless"] for c in m["classes"]]
    at = np.nonzero((np.nan_to_num(f["site_fraction[class]"])[..., dry].sum(-1) > 0) & np.isfinite(f["pr"]).all(-1))
    squares = MapGround(store, box, block=period, weather=weather, water_steps=steps, grown=grown, rivers=o / LINES, peat_evaporation="own", sunshine=True)
    fine = FineGround(squares, cells, box, climate=aged(cells, box, at, start, **air), coast=coast(raw, f["land_fraction"], f["elevation"], box, m["res"], FORESHORE), storms=seed)
    return Shared(fine), f


def borders(on, land):
    """Neighbouring land cells that differ in `on`: how many, and the share parted by a kilometre line. The window begins on one."""
    n = k = 0
    for ax in (0, 1):
        a, b = (np.take(v, range(on.shape[ax] - 1), ax) for v in (on, land)), (np.take(v, range(1, on.shape[ax]), ax) for v in (on, land))
        (on0, land0), (on1, land1) = a, b
        edge = land0 & land1 & (on0 != on1)
        line = np.arange(1, on.shape[ax]) % 10 == 0
        n, k = n + edge.sum(), k + (edge & (line[:, None] if ax == 0 else line)).sum()
    return int(n), float(k / max(n, 1))


def handed(which, ages=(11_000, 9_000, 6_000, 3_000, 0)):
    """What blocks of a run from 11,700 years ago give weald."""
    from wold.exchange import AMPLE
    from wold.history.peat import BOG_M

    from weald.processes.rates import VERY_POOR_BASE
    from weald.run.national import blocks

    was = {}
    for peat in which:
        mg, _ = ground(peat, FIRST, FIRST, period=5)
        fine = mg.fine
        land, rows = mg.grid.land, []
        print(f"\n{peat}: {PEAT.get(peat, 'no peat')}\n   label: {fine.under_squares.grown.label}; {land.sum():,} land cells in {len(fine.under_squares.at[0])} squares; bog by the cell: {fine.cell_bog is not None}", flush=True)
        for age in ages:
            y0 = FIRST - age - (5 if age == 0 else 0)
            fine.under_squares.last, fine.under_squares.done, mg.years = None, {}, {}
            got = {}
            for b in blocks(*mg.grid.shape, 85, 55, land):
                p = Part(mg, b, {}, np.zeros(14))
                for k, v in p.forcing(range(y0, y0 + 5)).items():
                    got.setdefault(k, np.zeros((*mg.grid.shape, *np.shape(v)[3:])))[p.part] = np.asarray(v[0], float)
            share, dry = got["site_fraction"], np.array([not c.treeless for c in mg.classes])
            bog, rest = share[..., -1], share[..., :-1] * dry[:-1]
            above = land & (share[..., dry].sum(-1) > 0)
            on = bog > 0.5 * share[..., dry].sum(-1)
            n, line = borders(on, above)
            say = f"   {age:6,} BP: {above.sum():,} cells above the sea, {int((share[above][:, dry] > 0).sum()):,} stands; bog {bog[above].sum() / above.sum():.1%} of them; {n:,} borders, {line:.1%} on kilometre lines"
            if fine.cell_bog is not None:
                k = np.flatnonzero(fine.under_squares.grown.age >= fine.slow_of)[-1]  # the last years before today are the century of 100 BP
                theirs = np.zeros(land.shape, bool)
                theirs[fine.at] = fine.cell_bog[k] & (fine.free > 0)
                off = above & (theirs != (bog > 0))
                never = np.zeros(land.shape, bool)
                never[fine.at] = np.isinf(fine._since(fine.slow_of))
                say += f"; {off.sum()} cells differ from the file's (bog from {BOG_M} m), {(off & never).sum()} of them on land the sea never had"
            print(say, flush=True)
            if (bog > 0).any():
                b_, r_ = above & (bog > 0), rest * above[..., None]
                mean = lambda v, r_=r_: float((v[..., :-1] * r_).sum() / r_.sum())  # noqa: E731
                summer = got["water_depth"][..., [4, 5, 6, 7, 8]].mean(-1)
                print(f"           on bog, and off it: base status {got['base_status'][..., -1][b_].max():.2f} at most, {mean(got['base_status']):.2f}; nitrogen {got['n_avail'][..., -1][b_].mean():.0f} kg N/ha, {'ample' if got['n_avail'][..., :-1][above].min() >= AMPLE else 'not ample'}; "
                      f"summer water at the middle {np.median(summer[..., -1][b_]):.2f} m, {np.median(summer[..., :-1][r_ > 0]):.1f}, and over 1 m down under {(summer[..., -1][b_] > 1).mean():.1%} of the bog; drought index {got['aet_pet_tm'][..., -1][b_].mean():.2f}, {mean(got['aet_pet_tm']):.2f}")
                if got["base_status"][..., -1][b_].max() > VERY_POOR_BASE:
                    raise ValueError("bog is handed over as better than very poor ground")
            rows.append(on & above)
        was[peat] = np.stack(rows)
    for a in which:
        for b in which[which.index(a) + 1 :]:
            print(f"\n{a} against {b}: mostly bog in one and not the other, share of land: " + ", ".join(f"{age:,} BP {(x != y).sum() / land.sum():.1%}" for age, x, y in zip(ages, was[a], was[b], strict=True)))


def piece(peat, side=5_000, ages=(9_000, 3_000)):
    """Windows of whole kilometres, all land today, by how near half of each is bog at both dates. No tree is looked at."""
    with np.load(out() / PEAT[peat]) as z:
        x, y = ((np.floor(z[k] / 1000)).astype(int) for k in ("cell_x", "cell_y"))
        from wold.history.grown import lasting
        from wold.history.peat import BOG_M

        on = lasting(z["cell_bog"], BOG_M)[[np.flatnonzero(z["age"] >= a)[-1] for a in ages]]
    n, rows = side // 1000, []
    for w in range(ISLE[0] // 1000, ISLE[2] // 1000 - n + 1):
        for s in range(ISLE[1] // 1000, ISLE[3] // 1000 - n + 1):
            here = (x >= w) & (x < w + n) & (y >= s) & (y < s + n)
            if here.sum() == (side // 100) ** 2:
                share = on[:, here].mean(1)
                rows.append((float(np.abs(share - 0.5).max()), w * 1000, s * 1000, *share.round(3)))
    for r in sorted(rows)[:5]:
        print(f"{r[1]} {r[2]} {r[1] + side} {r[2] + side}: bog " + ", ".join(f"{v:.0%} at {a:,} BP" for v, a in zip(r[3:], ages, strict=True)))


def build(a):
    from lake_district_sun import WORRELL_ZONE

    from weald.bench.common import make, recipe, taxa
    from weald.processes import rates
    from weald.run import national
    from weald.run.boxes import REP, boxes
    from weald.run.national import National, far_q_set

    national.SOW_STANDS = a.sow
    mg, f = ground(a.peat, a.start, a.years, tuple(a.box), a.period, a.water_steps, a.seed)
    elev, aspect = np.nan_to_num(f["elevation"].astype(float)), np.nan_to_num(f["aspect"].astype(float))
    extra = {"dams": 16.0 + (elev - 400.0) / 100.0, "gyc_share": rates.worrell_share(elev, 30.0, aspect, 0.0, WORRELL_ZONE)}  # as BoxGround's
    lib = taxa()
    main = Mainland(SEED, list(lib.names), a.box, a.start)
    crop = np.asarray(rates.counted_crop(list(lib.names), lib.arrays(("seed_m2",))["seed_m2"]), float) * main.there()
    cfg, name = boxes(young_end="middle", seedling_end="hill", bog="thin", drought_slopes="sun", changes={"slots": a.slots}, light_even=False, seed_rain=0.0, observe="stand",
                      **({"fit_slots": True} if a.fit else {}), **({"live_pool": a.pool} if a.pool else {}))

    def one(b):
        p = Isle(mg, b, extra, crop, seed_years=a.seed_years)
        p.mainland = main
        r = make(recipe(REP), p, lib=lib, chunk=a.period, dtype=a.dtype, **cfg)
        r.frames, r.bucket = True, a.bucket
        return r

    nat = National(one, mg.grid.ny, mg.grid.nx, a.block, a.block, mg.grid.land, cell_m=float(mg.grid.cell_m), seed=a.seed, state_copy=a.state, far="logsech", far_q=far_q_set("middle"), founder="weighted")
    nat.far_outer, nat.water = lambda y: main.far[main.at(y)], mg
    return nat, mg, lib, name


def taken(state):
    """Of a waiting block's stands, (2, rows, columns, classes): the trees on each, and the last place held, which is what fit_slots goes by."""
    n = np.asarray((state["fields"] if "idx" in state else state)["n"])
    on = n > 0
    got = np.stack([on.sum(-1), np.where(on.any(-1), on.shape[-1] - on[..., ::-1].argmax(-1), 0)])
    if "idx" not in state or "n" not in state["led"]:
        return got
    whole = np.zeros((2, int(np.prod(state["lead"]))), got.dtype)
    whole[:, state["idx"]] = got
    return whole.reshape(2, *state["lead"])


def run(a):
    import jax

    t0 = time.perf_counter()
    nat, mg, lib, name = build(a)
    print(f"{name}; {a.dtype}; {jax.devices()[0].platform}; peat {PEAT.get(a.peat, 'none')}", flush=True)
    where, built = Path(a.out), time.perf_counter() - t0
    where.mkdir(parents=True, exist_ok=True)
    dry = np.array([not c.treeless for c in mg.classes])
    ends, full, most, wide, stands = [], [], [], [], []

    def on_frame(y, fr):
        ends.append((y, round(time.perf_counter() - t0, 2)))
        full.append(round(float(nat.stands_full), 4))
        wide.append(max((b.runner._slots_run[-1] for b in nat.bl if b.runner._slots_run), default=a.slots))
        if y % 50 and y not in a.frames and y != a.years:
            return
        share = mg.fine.ground(y - 1)["site_fraction"]
        places = np.zeros((2, *share.shape), "i2")
        for b in nat.bl:
            places[(slice(None), slice(b.y0, b.y0 + b.ny), slice(b.x0, b.x0 + b.nx))] = taken(b.state)
        there = share[..., dry] > 0
        most.append([int(v) for v in np.percentile(places[0][..., dry][there], [50, 90, 99, 100])])
        stands.append(int(there.sum()))
        print(f"year {y}, {ends[-1][1]:.0f} s, {stands[-1]} stands, full {full[-1]}, trees on a stand at the middle, 90, 99 % and most {most[-1]}, places {wide[-1]}", flush=True)
        if y in a.frames or y == a.years:
            np.savez_compressed(where / f"frame_{a.start - y:05d}.npz", **{k: fr[k].astype("f4") for k in ("ba", "ca", "stems", "floor")}, share=share.astype("f4"), places=places, classes=[c.name for c in mg.classes], land=mg.grid.land, taxa=np.asarray(lib.names), bp=a.start - y, box=a.box, peat=a.peat, name=name)

    nat.run(range(a.years), a.period, on_frame)
    warm = [(b[1] - c[1]) / a.period for c, b in zip(ends, ends[1:], strict=False)]
    clock = {"name": name, "args": {k: v for k, v in vars(a).items()}, "blocks": len(nat.bl), "stands": stands[-1], "built_s": round(built, 1), "s_per_year": round(float(np.median(warm)), 4), "s_per_year_late": round(float(np.median(warm[-10:])), 4), "whole_s": round(time.perf_counter() - t0, 1),
             "parts_s": {k: round(v, 1) for k, v in nat.timing.items()}, "peak_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2), "full": max(full), "most_trees": most, "widest": max(wide), "ends": ends}
    (where / "clock.json").write_text(json.dumps(clock))
    print(json.dumps({k: v for k, v in clock.items() if k not in ("args", "ends")}), flush=True)


def jump(x, land):
    """How much more neighbours differ in x across kilometre lines than elsewhere; 1 where the lines leave no mark."""
    on, off = [], []
    for axis in (0, 1):
        both = np.take(land, range(1, land.shape[axis]), axis) & np.take(land, range(land.shape[axis] - 1), axis)
        line = np.broadcast_to(np.expand_dims(np.arange(1, land.shape[axis]) % 10 == 0, 1 - axis), both.shape)
        d = np.abs(np.diff(x, axis=axis))
        on.append(d[both & line])
        off.append(d[both & ~line])
    return float(np.concatenate(on).mean() / np.concatenate(off).mean())


def deep(files):
    """Trees on bog whose water lies over 1 m down against trees on the rest of the bog, of cells that are all bog."""
    for p in files:
        z = np.load(p)
        start = int(z["bp"]) + 300  # the tries' own first year, or a whole century before the frame
        mg, _ = ground(str(z["peat"]), start, 300, tuple(z["box"].tolist()), 5, 4, 1)
        g = {k: v[0] for k, v in mg.forcing(range(295, 300)).items()}
        d = g["water_depth"][..., -1, 4:9].mean(-1)
        bog = z["land"] & (z["share"][..., -1] > 0.99)
        for what, q in (("water within 1 m", bog & (d <= 1)), ("over 1 m down", bog & (d > 1)), ("no bog", z["land"] & (z["share"][..., -1] == 0) & (z["ca"].sum(-1) > 0))):
            if q.any():
                top = z["ca"][q].mean(0)
                print(f"{p}: {what}: {q.sum()} cells, crown {z['ca'][q].sum(-1).mean() / 1e4:.2f} of the ground, basal area {z['ba'][q].sum(-1).mean():.1f} m2/ha, " + ", ".join(f"{z['taxa'][i]} {top[i] / top.sum():.0%}" for i in np.argsort(-top)[:3]))


def lines(files):
    for p in files:
        z = np.load(p)
        dry = np.array([str(c) != "water" for c in z["classes"]])
        above = z["land"] & (z["share"][..., dry].sum(-1) > 0)
        n, k = borders(z["ca"].sum(-1) > TREED * 1e4, above)
        m, j = borders(z["share"][..., -1] > 0.5 * z["share"][..., dry].sum(-1), above)
        kinds = z["ca"].argmax(-1)
        led = [borders(kinds == i, above) for i in range(len(z["taxa"]))]
        parted = sum(c for c, _ in led) / 2  # each border of two leaders is counted by both
        leads = sum(c * s for c, s in led) / 2 / max(parted, 1)
        ca = z["ca"][above].sum(0)
        top = ", ".join(f"{z['taxa'][i]} {ca[i] / ca.sum():.0%}" for i in np.argsort(-ca)[:5])
        bog = z["share"][..., -1][above].mean()
        print(f"{p} ({z['peat']}, {int(z['bp']):,} BP): bog {bog:.0%}; bog's borders {m}, {j:.1%} on kilometre lines; the wood's {n}, {k:.1%}; wooded {(z['ca'].sum(-1) > TREED * 1e4)[above].mean():.0%}; "
              f"leaders' borders {parted:.0f}, {leads:.1%}; crown jumps {jump(z['ca'].sum(-1), above):.2f} times as much on the lines; crown {top}")


def blocks_of(files):
    """Places stepped and the largest block held, by how the island is cut, were each block as wide as its fullest stand asks (fit_slots' ladder, 192 to 6144) and were all at the one width."""
    for p in files:
        z = np.load(p)
        dry = np.array([str(c) != "water" for c in z["classes"]])
        on, last = (z["share"] > 0) & dry, z["places"][1]
        ladder = 192 * 2 ** np.arange(6)
        print(f"{p}: {on.sum()} stands, trees on them {np.percentile(z['places'][0][on], [50, 90, 99, 100]).astype(int)} (middle, 90, 99 %, most)")
        whole = ladder[np.searchsorted(ladder, last[on].max(), side="right")]
        for side in (50, 25, 10, 5):
            sums, big = 0, 0
            for y in range(0, on.shape[0], side):
                for x in range(0, on.shape[1], side):
                    cut = (slice(y, y + side), slice(x, x + side))
                    if on[cut].any():
                        wide = ladder[np.searchsorted(ladder, last[cut][on[cut]].max(), side="right")]
                        sums, big = sums + on[cut].sum() * wide, max(big, on[cut].size * wide)
            print(f"   blocks of {side / 10:g} km: {sums / on.sum():.0f} places a stand stepped, {sums / on.sum() / whole:.2f} of one width ({whole}); largest block {big / 1e6:.1f} M places, every habitat counted")


def picture(path, files):
    """Leading tree by cell, as the viewer paints it, two frames a row."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(2, len(files), figsize=(5.5 * len(files), 12), squeeze=False)
    seen = set()
    for (ax, low), p in zip(axes.T, files, strict=True):
        z = np.load(p)
        names, ca = [str(t) for t in z["taxa"]], z["ca"]
        lead = np.where(ca.sum(-1) > TREED * 1e4, ca.argmax(-1), -1)
        img = np.array([to_rgb(FEW)] + [to_rgb(COLOURS.get(t, OTHER)) for t in names])[lead + 1]
        img[~z["land"]] = 1
        ax.imshow(img, interpolation="nearest")
        crown = low.imshow(np.where(z["land"], ca.sum(-1) / 1e4, np.nan), cmap="Greens", vmin=0.6, vmax=1.6, interpolation="nearest")
        for a in (ax, low):
            a.set_xticks(np.arange(0, ca.shape[1] + 1, 10) - 0.5, [])
            a.set_yticks(np.arange(0, ca.shape[0] + 1, 10) - 0.5, [])
        ax.set_title(f"{int(z['bp']):,} years ago, {'peat by kilometre squares (old)' if str(z['peat']) == 'old' else 'peat by 100 m cells (new)' if str(z['peat']) == 'new' else str(z['peat'])}", fontsize=11)
        seen |= {names[i] for i in np.unique(lead) if i >= 0}
    axes[0, 0].set_ylabel("leading tree")
    axes[1, 0].set_ylabel("crowns over the ground")
    fig.subplots_adjust(left=0.05, right=0.98, top=0.96, bottom=0.13, wspace=0.04, hspace=0.04)
    fig.colorbar(crown, cax=fig.add_axes([0.3, 0.095, 0.4, 0.012]), orientation="horizontal", extend="both")
    fig.legend(handles=[Patch(color=FEW, label="few trees")] + [Patch(color=COLOURS.get(t, OTHER), label=t) for t in names if t in seen], loc="lower center", bbox_to_anchor=(0.5, 0.025), ncol=8, frameon=False)
    fig.text(0.5, 0.012, "By hectare; ticks are kilometres. One seed, 300 years from bare ground: a try of the ground, not Arran's history.", ha="center", fontsize=8.5, color="#555555")
    fig.savefig(path, dpi=130)
    print(path)


def main():
    how, rest = sys.argv[1], sys.argv[2:]
    if how == "handed":
        return handed(rest)
    if how == "piece":
        return piece(rest[0])
    if how == "lines":
        return lines(rest)
    if how == "deep":
        return deep(rest)
    if how == "blocks":
        return blocks_of(rest)
    if how == "picture":
        return picture(rest[0], rest[1:])
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--peat", choices=(*PEAT, "none"), required=True)
    p.add_argument("--box", type=int, nargs=4, default=list(ISLE))
    for k, v in {"start": FIRST, "years": 300, "period": 5, "block": 50, "slots": 3072, "seed": 1, "water-steps": 4}.items():
        p.add_argument(f"--{k}", type=int, default=v)
    p.add_argument("--seed-years", type=int, default=0, help="for the first so many years every cell gets 5 %% of the crop of each kind that the mainland then sends: stands in for the island's own wood where a try starts in the middle")
    p.add_argument("--dtype", choices=("float64", "float32"), default="float32")
    p.add_argument("--state", default="compact")
    p.add_argument("--frames", type=int, nargs="+", default=[])
    p.add_argument("--pool", type=float)
    p.add_argument("--sow", type=int, default=256, help="stands planted with the mainland's seed in one go, filled up to this; the runner's own is 2,048")
    p.add_argument("--bucket", type=int, default=128, help="a block's stands are filled up to a multiple of this; the runner's own 1,024 is eight times what 1 km holds")
    p.add_argument("--fit", action="store_true")
    run(p.parse_args(rest))


if __name__ == "__main__":
    main()
