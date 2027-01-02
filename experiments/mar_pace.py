"""Building #4. One open year in Derry, no arrivals. uv run python experiments/mar_pace.py"""
import jax.numpy as jnp
import numpy as np

from weald.bench.common import make, recipe, taxa
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.run.boxes import REP, boxes

# Pearson et al. (2011), sections 3.1.1 and Fig. 7. Repeat each mean all year.
DEPTHS = (0.07, 0.35, 0.43)


def increments(bog, pace):
    # As bench_box/mar_lodge.py, retain the wet class here for every depth.
    g = SyntheticGround.sites([dict(t_mean=5.5, t_amp=6.5, precip=1100., wetness=1.)] * len(DEPTHS), cell_m=25.)
    cfg, _ = boxes(young_end="low", seedling_end="hill", bog=bog, drought_slopes=g.pet_form,
                   changes=dict(leaf_crown=(), drought_keep=(), patch_m2=625., slots=160, seedling_pace=pace, leaf_stem="off"),
                   edges="wrapped", light_even=True, seed_rain=0.)
    r = make(recipe(REP), g, lib=taxa(["pine", "birch"]), **cfg)
    m = r.model
    p = m.live(r.params)
    f = {k: jnp.asarray(v[0]) for k, v in g.forcing(range(1)).items()}
    f.update(dams=jnp.full(g.grid.shape, 16.), gyc_share=jnp.full(g.grid.shape, 0.8))
    if bog == "thin":
        f["water_depth"] = jnp.broadcast_to(jnp.array(DEPTHS)[:, None, None, None], f["site_fraction"].shape + (12,))
    st = r.init_state(0)
    floor, drv = m._rates(st, f, p)[4:6]
    edges = np.array(rates.SEEDLING_EDGES[:-1])
    for i in (1, 3):
        # Start one already established seedling per kind. Measure the shift in
        # mean class height. Neither class can leave the stage in a year.
        initial = st | {"sdl": st["sdl"].at[..., i].set(1.)}
        out, after = m._seedlings(initial, jnp.zeros_like(drv["est_ok"]), floor, drv, f, p)
        assert not np.any(out)
        cm = 100 * (np.asarray(after["sdl"]) @ (edges - edges[i]))
        for j, kind in enumerate(r.lib.names):
            print(bog, pace, kind, i, cm[:, 0, 2, j].round(4))


if __name__ == "__main__":
    increments("none", "hold")
    increments("thin", "hold")
    increments("thin", None)
