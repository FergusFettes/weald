"""Building. Complete the two missing arms of esc_rannoch's comparison."""
import runpy
import sys
from pathlib import Path
from unittest.mock import patch

import jax.numpy as jnp

from weald.bench.common import taxa
from weald.processes import rates

# british15 order is also the last axis of esc_share. Keep all seven old
# ratings (including the three old loans) in both arms.
direct = {"oak", "ash", "elm", "alder", "lime"}
loans = {"hazel", "holly", "yew"}
omit = {"direct-only": loans, "loans-only": direct}[sys.argv.pop(2)]
names = taxa().names
assert direct <= rates.ESC_WARM.keys() and loans <= rates.ESC_LOANS.keys()
assert direct | loans | {"beech", "pine", "birch", "aspen", "rowan", "willow", "juniper"} == set(names)
mask = jnp.asarray([name in omit for name in names])
share = rates.esc_share


def partial_share(at5, dams, p, floor=True):
    # Reproduce da4a964's full share only for the explicitly omitted group.
    return jnp.where(mask, 1.0, share(at5, dams, p, floor))


print("Old full share for", sorted(omit), flush=True)
with patch.object(rates, "esc_share", partial_share):
    runpy.run_path(str(Path(__file__).with_name("esc_rannoch.py")), init_globals={"omitted": omit})
