"""Building. Growth with summer water at 0.2 m over growth at 0.6 m, full light, warm, fed, no drought, by the preset's own functions (fylde_moved.yaml).

uv run python experiments/fylde_growth.py"""

import jax.numpy as jnp
import numpy as np

from weald.bench.common import runner, taxa
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.run.boxes import boxes

KINDS = ("pine", "birch", "alder")
SHOWN = {"off bog": 0.3, "bog": 0.1}  # base status, over and under rates.VERY_POOR_BASE


def main():
    cfg, name = boxes(young_end="low", seedling_end="hill", bog="thin", drought_slopes="sun")
    lib = taxa()
    print(name)
    for guess in (None, 0.1, 0.3):
        g = SyntheticGround.sites([{"t_mean": 10.0, "precip": 1200}], patches=1)
        r = runner("bins", g, lib=lib, wet_slope=cfg["wet_slope"], wet_slope_guess=guess, combine=cfg.get("combine", "square_root"), wet_growth=cfg.get("wet_growth", "table"), wet_combine=cfg.get("wet_combine", "inside"))
        model, p = r.model, r.params
        for where, base in SHOWN.items():
            grown = {}
            for depth, wetness in ((0.2, 1.0), (0.6, 0.0)):  # alder reads wold's wetness: its most, and none
                full = (1, 1, 1, len(lib.names))
                f_wet = jnp.broadcast_to(jnp.clip(1 - wetness * (1 - jnp.asarray(p["wl_tol"])), 0, 1), full)
                water = jnp.full((1, 1, 1, 12), depth)
                out = model._wet({"water_depth": water}, p, None, full, jnp.float32, {"est_ok": jnp.ones(full), "f_wet": f_wet}, jnp.full((1, 1, 1), base))
                one = jnp.ones(full)
                _, red = rates.optimum_times_reduction(1.0, one, {"f_gdd": one, "f_drought": one, "f_wet": out["f_wet"]}, p, how=model.cfg.combine, wet=model.cfg.wet_combine)
                grown[depth] = np.asarray(red)[0, 0, 0]
            share = grown[0.2] / grown[0.6]
            print(f"guess {guess}, {where}: " + ", ".join(f"{k} {share[lib.names.index(k)]:.2f}" for k in KINDS))


if __name__ == "__main__":
    main()
