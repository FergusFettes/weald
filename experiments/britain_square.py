"""Building. Today's box preset run as a piece of Britain: wold's map cut in blocks under National (britain_square.yaml).

WOLD_RAW_PATH set; uv run --with-editable WOLD python experiments/britain_square.py run STORE LINES OUT [--km 50] [--block 25] [--years 600] [--period 5] [--split 1] [--slots 3072] ...
uv run python experiments/britain_square.py mixing OUT/frame_00300.npz ...

OUT is a folder: clock.json, and a frame (trunk and crown by square and kind) at each year of --frames. No state is kept unless --checkpoint names a place for it."""

import argparse
import json
import resource
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
MIDDLE = (375000, 105000)  # Dorset and the Blackmoor Vale; smaller windows sit inside the 50 km one
SEED_OUTSIDE = 0.05  # of each kind's crop, on every square every year, as sun_boxes.py gives its boxes


class Part:
    """One block's view of the shared MapGround, with what BoxGround adds for a box, and each habitat as `split` stands."""

    def __init__(self, mg, b, extra, crop, split=1, seed_years=None):
        from weald.ground.contract import FIELDS

        self.mg, self.part, self.split, self.crop, self.seed_years = mg, (slice(b.y0, b.y0 + b.ny), slice(b.x0, b.x0 + b.nx)), split, crop, seed_years
        self.grid = replace(mg.grid, ny=b.ny, nx=b.nx, y0=mg.grid.y0 + b.y0, x0=mg.grid.x0 + b.x0, land=mg.grid.land[self.part])
        self.classes = tuple(c for c in mg.classes for _ in range(split))
        self.pet_form, self.extra = mg.pet_form, {k: v[self.part] for k, v in extra.items()}
        self.seed_add = self.seed_near = None
        self.by_class = {k.split("[")[0] for k, v in FIELDS.items() if "class" in v[2]}

    def static(self):
        return {k: v[self.part] for k, v in self.mg.static().items()}

    def forcing(self, years):
        f = dict(self.mg.forcing(years, self.part))
        sh = (len(years), self.grid.ny, self.grid.nx)
        for k in list(f):
            if self.split > 1 and k.split("[")[0] in self.by_class and np.ndim(f[k]) >= 4 and np.shape(f[k])[3] == len(self.mg.classes):
                f[k] = np.repeat(np.asarray(f[k]), self.split, axis=3) / (self.split if k == "site_fraction" else 1)
        on = np.array([self.seed_years is None or y < self.seed_years for y in years], float)
        seed = np.broadcast_to(SEED_OUTSIDE * self.crop, (*sh, len(self.crop))) * on[:, None, None, None]
        f["seed_in"] = seed if self.seed_add is None else seed + self.seed_add
        if self.seed_near is not None:
            f["seed_near"] = np.broadcast_to(self.seed_near, seed.shape).astype("f4")
        return f | {k: np.broadcast_to(v, sh).copy() for k, v in self.extra.items()}

    def accept(self, year, fields):
        cc = np.asarray(fields["crown_cover"])
        self.mg.accept(year, {"crown_cover": cc.reshape(*cc.shape[:-1], -1, self.split).mean(-1)}, self.part)


def ground(a):
    """wold's map of the window, and the exposure fields it does not hand over: (ground, {field: (ny, nx)})."""
    import wold
    from lake_district_sun import WORRELL_ZONE
    from sun_boxes import today
    from wold.exchange import Dealt
    from wold.sources import Raw

    from weald.processes import rates

    half, (x, y) = a.km * 500, a.middle
    box = (x - half, y - half, x + half, y + half)
    raw = Raw.default(download=False)
    first = wold.MapGround(a.store, box, rivers=Path(a.lines), evaporation="warmth")
    weather = Dealt(raw, *first.squares, first.fields["dtr"], today(a.store, raw, first.squares, a.arm), a.years + a.period, seed=a.seed)
    mg = wold.MapGround(a.store, box, rivers=Path(a.lines), block=a.period, weather=weather, storms=a.seed, water_steps=a.water_steps, **({"sunshine": True} if a.sunshine else {}))
    f = wold.store.fetch(box, "open", a.store).fields
    elev, aspect = np.nan_to_num(f["elevation"].astype(float)), np.nan_to_num(f["aspect"].astype(float))
    return mg, {"dams": 16.0 + (elev - 400.0) / 100.0, "gyc_share": rates.worrell_share(elev, 30.0, aspect, 0.0, WORRELL_ZONE)}  # as BoxGround's


def assemble(mg, extra, a):
    """The preset on any ground whose forcing and accept take a `part`, in blocks under National."""
    from sun_boxes import SLOPES

    from weald.bench.common import make, recipe, taxa
    from weald.core.model import RAW
    from weald.processes import rates
    from weald.run.boxes import REP, boxes
    from weald.run.national import National, far_q_set

    lib = taxa()
    crop = np.asarray(rates.counted_crop(list(lib.names), lib.arrays(("seed_m2",))["seed_m2"]), float)
    cfg, name = boxes(young_end="middle", seedling_end="hill", bog="thin", drought_slopes=SLOPES[a.arm], changes={"slots": a.slots}, light_even=not a.sunshine, seed_rain=0.0, observe="stand",
                      **({"fit_slots": True} if a.fit else {}), **({"live_pool": a.pool} if a.pool else {}))

    def one(b):
        r = make(recipe(REP), Part(mg, b, extra, crop, a.split, a.seed_years), lib=lib, chunk=a.period, dtype=a.dtype, **cfg)
        r.frames = True
        r.stands, step = {}, r.run

        def watched(yrs, **kw):  # National sums the stands of a square; a frame keeps them apart too
            st, raw, area = step(yrs, **kw)
            if yrs.stop in a.frames:
                r.stands = {f"stand_{k}": np.asarray(raw[-1][..., RAW.index(k)], "f4") for k in ("ba", "ca")} | {"stand_area": np.asarray(area[-1], "f4")}
            return st, raw, area

        r.run = watched
        return r

    far = {"far": "logsech", "far_q": far_q_set("middle"), "founder": "weighted"} if a.far else {}
    nat = National(one, mg.grid.ny, mg.grid.nx, a.block, a.block, mg.grid.land, cell_m=float(mg.grid.cell_m), seed=a.seed, state_copy=a.state, **far)
    nat.water = mg
    return nat, lib, name


def run(a):
    import jax

    t0 = time.perf_counter()
    mg, extra = ground(a)
    nat, lib, name = assemble(mg, extra, a)
    print(f"{name}; {a.dtype}; {jax.devices()[0].platform}", flush=True)
    share = np.nan_to_num(mg.forcing(range(1))["site_fraction"][0])
    stands = int(((share > 0) & np.array([not c.treeless for c in mg.classes])).sum()) * a.split
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    built, ends, full, peak, wide = time.perf_counter() - t0, [], [], [], []
    y0 = nat.load(Path(a.resume)) if a.resume else 0

    def on_frame(y, fr):
        ends.append((y, round(time.perf_counter() - t0, 2)))
        full.append(round(float(nat.stands_full), 4))
        peak.append(max(int((np.asarray(b.state["fields" if "idx" in b.state else slice(None)]["n"]) > 0).sum(-1).max()) for b in nat.bl if b.state is not None) if y % 50 == 0 or y == (a.stop or a.years) else None)
        wide.append(max((b.runner._slots_run[-1] for b in nat.bl if b.runner._slots_run), default=a.slots))
        if y in a.frames or y == (a.stop or a.years):
            apart = {}
            for b in nat.bl:
                for k, v in b.runner.stands.items():
                    apart.setdefault(k, np.zeros((*mg.grid.shape, *v.shape[2:]), "f4"))[b.y0 : b.y0 + b.ny, b.x0 : b.x0 + b.nx] = v
            np.savez_compressed(out / f"frame_{y:05d}.npz", **{k: fr[k].astype("f4") for k in ("ba", "ca", "stems", "floor")}, **apart, split=a.split, classes=[c.name for c in mg.classes], land=mg.grid.land, taxa=np.asarray(lib.names), year=y, seed=a.seed)
        if y % 50 == 0:
            print(f"year {y}, {ends[-1][1]:.0f} s, full {full[-1]}, most trees on a stand {peak[-1]}", flush=True)

    nat.run(range(y0, a.stop or a.years), a.period, on_frame, **({"checkpoint": Path(a.checkpoint), "every": a.save_every} if a.checkpoint else {}))
    warm = [(b[1] - c[1]) / a.period for c, b in zip(ends, ends[1:])]
    clock = {"name": name, "args": {k: v for k, v in vars(a).items() if k not in ("store", "lines")}, "land": int(mg.grid.land.sum()), "stands": stands, "blocks": len(nat.bl), "built_s": round(built, 1),
             "first_period_s": round(ends[0][1] - built, 1), "s_per_year": round(float(np.median(warm)), 4) if warm else None, "s_per_year_late": round(float(np.median(warm[-5:])), 4) if warm else None, "whole_s": round(time.perf_counter() - t0, 1),
             "parts_s": {k: round(v, 1) for k, v in nat.timing.items()}, "peak_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2), "full": max(full), "most_trees": max(p for p in peak if p is not None), "widest": max(wide), "wide_half": int(np.median(wide)), "ends": ends}
    (out / "clock.json").write_text(json.dumps(clock))
    print(json.dumps({k: v for k, v in clock.items() if k not in ("args", "ends")}), flush=True)


def mixing(files):
    """The measures of tree-lib/reports/britain-singles-2/mixing.py, on ground with more than 0.3 of crown: by square, by habitat in a square, by stand; then by kind of ground."""
    for p in files:
        z = np.load(p)
        names, classes, split = [str(t) for t in z["taxa"]], [str(c) for c in z["classes"]], int(z["split"])
        by = lambda v, classes=classes, split=split: v.reshape(*v.shape[:2], len(classes), split, *v.shape[3:])  # noqa: E731
        ca, area = by(z["stand_ca"].astype(float)), by(z["stand_area"].astype(float)) * (np.array(classes) != "water")[:, None]
        for k in ("ca", "ba"):
            v = by(z[f"stand_{k}"].astype(float))
            for name, x, crown, ground in (("square", v.sum((2, 3)), ca.sum((2, 3)), np.where(z["land"], 1e6, 0)), ("habitat", v.sum(3), ca.sum(3), area.sum(3)), ("stand", v, ca, area)):
                on = (ground > 0) & (crown.sum(-1) > 0.3 * ground)
                s = x[on] / x[on].sum(-1, keepdims=True)
                top = s.max(1)
                print(f"{p} year {int(z['year'])} {k} by {name}: {on.sum()} of {(ground > 0).sum()} wooded; leader {np.median(top):.3f}; over 90 % one kind {100 * (top > .9).mean():.1f} %, over 75 % {100 * (top > .75).mean():.1f} %; "
                      f"kinds at 5 % or more {(s >= .05).sum(1).mean():.2f}; effective {np.median(1 / (s**2).sum(1)):.2f}; leads " + ", ".join(f"{names[i]} {100 * n / on.sum():.0f} %" for i, n in sorted(enumerate(np.bincount(s.argmax(1), minlength=len(names))), key=lambda q: -q[1])[:4]))
            whole = v.sum((0, 1, 3))
            for name, x in [("all", whole.sum(0))] + [(c, whole[i]) for i, c in enumerate(classes) if whole[i].sum() > 0]:
                s = x / x.sum()
                print(f"   {k} {name}: oak {100 * s[names.index('oak')]:.1f} %; " + ", ".join(f"{names[i]} {100 * s[i]:.1f}" for i in np.argsort(-s)[:7]))


def main():
    if sys.argv[1] == "mixing":
        return mixing(sys.argv[2:])
    p = argparse.ArgumentParser()
    for k in ("store", "lines", "out"):
        p.add_argument(k)
    for k, v in {"km": 50, "block": 25, "years": 600, "period": 5, "split": 1, "slots": 3072, "seed": 1, "water-steps": 4, "save-every": 50}.items():
        p.add_argument(f"--{k}", type=int, default=v)
    p.add_argument("--middle", type=int, nargs=2, default=MIDDLE, metavar=("EAST", "NORTH"), help="middle of the window, m")
    p.add_argument("--stop", type=int, help="end here, with the weather of the whole --years, to go on with --resume")
    p.add_argument("--arm", choices=("warmth", "sun"), default="sun")
    p.add_argument("--dtype", choices=("float64", "float32"), default="float64")
    p.add_argument("--state", default="compact")
    p.add_argument("--seed-years", type=int, help="seed from outside falls only in the first so many years")
    p.add_argument("--frames", type=int, nargs="+", default=[100, 200, 300, 400, 500, 600])
    p.add_argument("--pool", type=float)
    for k in ("fit", "far", "sunshine"):
        p.add_argument(f"--{k}", action="store_true")
    p.add_argument("--checkpoint")
    p.add_argument("--resume")
    run(p.parse_args(sys.argv[2:]))


if __name__ == "__main__":
    main()
