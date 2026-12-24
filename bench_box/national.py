"""Great Britain (or a window of it) in blocks through the Holocene, with edge seed from landsim's continental dates,
seed across block edges and far founders. Frames each period to bench_box/<label>/frame_<bp>.npz."""
import json, os, sys, time
from pathlib import Path
import jax, numpy as np
from weald.bench.common import runner
from weald.ground.landsim import LandsimGround
from weald.run.national import National
from weald.taxa.library import load
arm = json.loads(sys.argv[1]); label = arm.pop("label")
S = Path(os.environ.get("LANDSIM", "/work/landsim")); E = Path(os.environ.get("EDGES", "edges/edges.json"))
Y0, X0, NY, NX = arm.pop("window", [0, 0, 1300, 1100]); by, bx = arm.pop("block", [260, 220])
years = arm.pop("years", 11700); period = arm.pop("period", 100); far = arm.pop("far", "logsech"); resume = arm.pop("resume", False)
lib = load("british15").subset(arm.pop("taxa", ["birch", "pine", "hazel", "oak", "elm", "alder", "lime", "ash", "beech", "willow", "juniper", "aspen", "yew", "holly"]))
out = Path("bench_box") / label; out.mkdir(parents=True, exist_ok=True)
def make(b):
    g = LandsimGround(S / "stores/britain-1km.zarr", S / "forcing/britain-1km/delta-hadcm3", S / "water/water/run50.zarr",
                      y0=Y0 + b.y0, x0=X0 + b.x0, ny=b.ny, nx=b.nx, edges=E, taxa=tuple(lib.names))
    r = runner("bins", g, lib=lib, gdd_scale="gdd5", seed_rain=0.0, **arm); r.chunk, r.hold, r.frames = period, True, True
    return r
import zarr
w = zarr.open_group(str(S / "water/water/run50.zarr"), mode="r")
land = (np.asarray(w["wetland_type"][:, Y0:Y0 + NY, X0:X0 + NX]) != 255).any(0)
t0 = time.time()
nat = National(make, NY, NX, by, bx, land, far=far, state_copy=arm.pop("state_copy", "sync"))
print(json.dumps(dict(blocks=len(nat.bl), land=int(land.sum()), build_s=round(time.time() - t0))), flush=True)
def on_frame(y, fr):
    bp = 11700 - y
    np.savez_compressed(out / f"frame_{bp:05d}.npz", ba=(fr["ba"] / 100).astype(np.float16), ca=(fr["ca"] / 1e6).astype(np.float16),
                        hmax=fr["hmax"].astype(np.float16), far=fr["far"], bp=bp)
    print(json.dumps(dict(bp=bp, s=round(time.time() - t0), far=int(fr["far"].sum()), timing={k: round(v) for k, v in nat.timing.items()},
                          ca_km2={t: round(float(v)) for t, v in zip(nat.taxa, (fr["ca"] / 1e6).sum((0, 1)))})), flush=True)
ck = out / "state.pkl"
y0 = nat.load(ck) if resume and ck.exists() else 0
print(json.dumps(dict(from_year=y0)), flush=True)
nat.run(range(y0, years), period, on_frame, checkpoint=ck)
np.savez(out / "meta.npz", taxa=np.asarray(nat.taxa), land=land, window=np.asarray([Y0, X0, NY, NX]))
dt = time.time() - t0
print(json.dumps(dict(label=label, s=round(dt), timing={k: round(v) for k, v in nat.timing.items()}, us_cell_yr=round(dt / years / int(land.sum()) * 1e6, 3),
                      gpu_peak_gb=round((jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0) / 1e9, 2))))
