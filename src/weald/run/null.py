"""A model that does nothing: it reads the ground and writes an all-zero observation table."""

from __future__ import annotations

import numpy as np

from ..ground.contract import Ground, classes_of
from ..observe import table as obs


def run_null(ground: Ground, years: range, taxa: list[str]):
    g = ground.grid
    f = ground.forcing(years)
    area = f["site_fraction"] * g.cell_area
    names = [c.name for c in classes_of(ground)]
    shape = (len(years), g.ny, g.nx, len(names), len(taxa), len(obs.QUANTITIES))
    return obs.from_arrays(np.zeros(shape), area, np.array(list(years)), taxa, names)
