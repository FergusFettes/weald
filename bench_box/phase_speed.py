"""Time each phase of one dense year on a 1 km catena: ms per year and µs per cell-year."""
import json, sys, time
import jax, jax.numpy as jnp, numpy as np
from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround

arm = json.loads(sys.argv[1]); n = int(arm.pop("n", 100))
g = SyntheticGround.landform("catena", n=n, cell_m=1000.0)
r = runner("bins", g, **arm); m = r.model
st, raw, _ = r.run(range(0, 20)); jax.block_until_ready(raw)
dt_ = st["n"].dtype
f = jax.tree.map(lambda a: jnp.asarray(a)[0].astype(dt_) if jnp.issubdtype(jnp.asarray(a).dtype, jnp.floating) else jnp.asarray(a)[0], r.forcing(range(20, 21)))
P = r.params; p = m.live(P); y = jnp.int32(20); seed = jnp.uint32(0); gc = r.gcell
cells = n * n
def tm(name, fn, *a):
    j = jax.jit(fn); o = j(*a); jax.block_until_ready(o); t = time.time()
    for _ in range(10): o = j(*a)
    jax.block_until_ready(o); dt = (time.time() - t) / 10
    print(f"{name:12s} {dt*1e3:8.2f} ms {dt/cells*1e6:7.2f} us/cell"); return o
tm("step", lambda s: m.step(s, f, y, P, seed, gc), st)
tm("rates", lambda s: m._rates(s, f, p), st)
a = tm("phase_a", lambda s: m.phase_a(s, f, p, y, seed, gc), st)
st2, seeds_t, floor, drv, deaths, area = a
dens = tm("seed_density", lambda s: m.seed_density(s, area, tiled=m.cfg.tiles), seeds_t)
b = tm("phase_b", lambda s, d: m.phase_b(s, d, floor, drv, f, p, y, seed, gc, area), st2, dens)
tm("observe", lambda s: m.observe(s, p, b[1], deaths, area), b[0])
print("device", jax.devices()[0])
h_, n_, pe_, gather_ = m._elements(st, p); area_ = st["frac"] * m.cell_area
tau = tm("tau", lambda s: m._tau(s, h_, n_, pe_, area_), st)
from weald.processes.registry import get as _get
lm = tm("beer_lambert", lambda t: _get("light", "layered_beer_lambert").fn(t), tau)
env = tm("env", lambda s: m._env(f, s, tau.sum(-1), p), st)
drv = tm("drivers", lambda e: _get("drivers", m.cfg.drivers).fn(e, p, m.cfg.off), env)
full = st["frac"].shape + (m.T,)
drv = {k: jnp.broadcast_to(v, full).astype(st["frac"].dtype) for k, v in drv.items()}
tm("wet", lambda d: m._wet(f, p, None, full, st["frac"].dtype, d), drv)
tm("light_at", lambda l: m._light_at(l, h_), lm[0])
tm("elements", lambda s: m._elements(s, p)[:2], st)
R_ = jax.jit(lambda s: m._rates(s, f, p))(st)
area_r, h_r, n_r, pe_r, floor_r, drv_r, drv_e_r, L_r, g_r, Rr = R_
tm("growth", lambda L: _get("growth", "optimum_times_reduction").fn(h_r, L, drv_e_r, pe_r, m.cfg.combine, m.cfg.light_curve, m.cfg.wet_combine), L_r)
tm("seed_prod", lambda h: _get("seed", "per_crown_area").fn(h, drv_e_r, pe_r) * n_r, h_r)
