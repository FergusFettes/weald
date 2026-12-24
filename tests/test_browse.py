"""weald's copy of wights.browse (wights c1d4ab5) answers wights' own cases, in numpy and in jax."""
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from weald.processes import browse

Z = np.load(Path(__file__).parent / "data" / "browse_cases.npz")
IN = {k[3:]: Z[k] for k in Z.files if k.startswith("in_")}
TREES = [str(t) for t in Z["trees"]]


def answers(z, xp):
    on = browse.offer(z["stems"], z["dbh"], z["height"], z["seedlings"], xp=xp)
    out = {"known": browse.known(z["grass_round"]), "offer": on}
    for k, rule in browse.HELD.items():
        eaten = out[f"taken_{k}"] = browse.taken(z["deer"], on.sum(-1), z["crowns"], z["floor"], z["grass"], z["grass_round"], rule, xp=xp)
        out[f"square_{k}"] = eaten * z["land"]
        for name, table in (("scottish", browse.SCOTTISH), ("hainich", browse.HAINICH)):
            bitten = browse.split(eaten, on, xp.asarray([table[t] for t in TREES]), xp=xp)
            out |= {f"{what}_{k}_{name}": v for what, v in browse.effect(bitten, xp=xp).items()}
    return out


@pytest.mark.parametrize("xp", [np, jnp])
def test_copy_answers_wights_cases(xp):
    got = answers({k: xp.asarray(v) for k, v in IN.items()}, xp)  # weald runs jax in float64
    for k in (k[4:] for k in Z.files if k.startswith("out_")):
        np.testing.assert_allclose(np.asarray(got[k]), Z["out_" + k], rtol=1e-9, atol=1e-12, err_msg=k)
