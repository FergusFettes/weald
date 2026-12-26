"""Run B on wold's tile (laptop only: the weather is real years). Arm json: label, N (years between exchanges), classes 8|5,
hold, seed, start (years BP of year 0), years. Run from wold's checkout so its raw folder is found. Frames each century."""
import json, os, sys, time
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, os.environ["WOLD_EXPERIMENTS"])
from tile_ground import tile  # noqa: E402

from weald.bench.common import runner  # noqa: E402
from weald.core.model import RAW  # noqa: E402
from weald.taxa.library import load  # noqa: E402

W = Path(os.environ["WOLD_OUT"])
JOIN5 = [[0], [1], [2], [3], [4, 5], [6, 7]]  # lower + mid slope, upper slope + steep


class Joined:
    """A MapGround with classes joined: per-class fields averaged by area, crowns handed back to each member."""

    def __init__(self, g, groups):
        self.g, self.groups, self.grid = g, groups, g.grid
        w = np.asarray(g.share)[g.grid.land].sum(0)
        self.classes = tuple(replace(g.classes[m[0]], name="+".join(g.classes[i].name for i in m),
                                     wetness=float(np.average([g.classes[i].wetness for i in m], weights=w[m] + 1e-12))) for m in groups)

    def __getattr__(self, k):
        return getattr(self.g, k)

    def _join(self, v, frac):
        out = []
        for m in self.groups:
            f = frac[..., m]
            fe = f.reshape(f.shape + (1,) * (v.ndim - f.ndim))
            out.append((v[:, :, :, m] * fe).sum(3) / np.maximum(fe.sum(3), 1e-12))
        return np.stack(out, 3)

    def forcing(self, years):
        f = self.g.forcing(years)
        frac, n = f["site_fraction"], len(self.g.classes)
        o = {}
        for k, v in f.items():
            if k == "site_fraction":
                o[k] = np.stack([v[..., m].sum(-1) for m in self.groups], -1)
            elif v.ndim >= 4 and v.shape[3] == n:
                o[k] = self._join(v, frac).astype(v.dtype)
            else:
                o[k] = v
        return o

    def accept(self, year, fields):
        c = np.asarray(fields["crown_cover"])
        full = np.zeros(c.shape[:-1] + (len(self.g.classes),), "f4")
        for j, m in enumerate(self.groups):
            full[..., m] = c[..., j : j + 1]
        self.g.accept(year, {"crown_cover": full})


class Held:
    """weald's hold on a ground that must be read every year: all N years go to wold, the first comes to the trees."""

    def __init__(self, g, n):
        self.g, self.n, self.grid, self.classes = g, n, g.grid, g.classes

    def __getattr__(self, k):
        return getattr(self.g, k)

    def forcing(self, years):
        f = self.g.forcing(range(years.start, years.start + self.n))
        return {k: v[: len(years)] for k, v in f.items()}

    def accept(self, year, fields):
        self.g.accept(year, fields)


arm = json.loads(sys.argv[1])
label, N, ncls = arm["label"], arm.get("N", 1), arm.get("classes", 8)
start, years, seg = arm.get("start", 6000), arm.get("years", 1000), 100
out = Path(os.environ.get("BENCH_OUT", "out/runb")) / label
out.mkdir(parents=True, exist_ok=False)
t0 = time.time()
# store and peat go together: gb-68f4a91 with peat-nation-68f4a91 (from 24 Dec); old runs name the old three in the arm
g = tile(str(W / arm.get("store", "gb-68f4a91/natural")), str(W / arm.get("peat_in", "peat-nation-68f4a91/in-sea-open.npz")),
         str(W / arm.get("peat", "peat-nation-68f4a91/nation-washes-3.0-lakes.npz")),
         start, years, N, 4)
ground = Joined(g, JOIN5) if ncls == 5 else g
hold = bool(arm.get("hold", False))
ground = Held(ground, N) if hold else ground
seen = {}
inner = ground.forcing


def forcing(yrs):
    f = inner(yrs)
    seen["wetness"], seen["site_fraction"] = f["wetness"][-1], f["site_fraction"][-1]
    return f


ground.forcing = forcing
lib = load("british15")
lib = lib.subset([n for n in lib.names if n != "rowan"])
r = runner("bins", ground, lib=lib, n_bins=10, dtype="float32", dispersal="two_dt", support_m=12000.0, disperse_method="fft", seed_rain=1.0, chunk=N, hold=hold)
r.frames = True
build = time.time() - t0
st, steps = None, 0.0
ib, ic, ih = RAW.index("ba"), RAW.index("ca"), RAW.index("hmax")
for a in range(0, years, seg):
    t = time.time()
    st, raw, area = r.run(range(a, a + seg), seed=arm.get("seed", 0), state=st)
    raw, area = np.asarray(raw[-1]), np.asarray(area[-1])
    steps += time.time() - t
    np.savez_compressed(out / f"frame_{a + seg:05d}.npz", ba=raw[..., ib].astype("f4"), ca=raw[..., ic].astype("f4"), hmax=raw[..., ih].max(-2).astype("f4"),
                        area=area.astype("f4"), wetness=seen["wetness"], site_fraction=seen["site_fraction"])
    land = g.grid.land
    ba = raw[..., ib].sum((-1, -2))[land].sum() / (land.sum() * 100)
    ca = raw[..., ic].sum(-2)[land].sum(0)
    print(json.dumps(dict(year=a + seg, bp=start - a - seg, s=round(time.time() - t0), ba_m2ha=round(float(ba), 2),
                          share={n: round(float(v / ca.sum()), 3) for n, v in zip(lib.names, ca) if v / ca.sum() > 0.01})), flush=True)
np.savez(out / "meta.npz", taxa=np.asarray(lib.names), classes=np.asarray([c.name for c in ground.classes]), land=g.grid.land)
print(json.dumps(dict(arm=arm, build_s=round(build, 1), run_s=round(steps, 1), s_per_yr=round(steps / years, 4))), flush=True)
