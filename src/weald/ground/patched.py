"""k patches per stand: every site class split into k equal sub-classes, each with its own random keys and its own
stand history. Climate, soil and seed stay shared within the cell. k = 1 is the ground unchanged."""
import dataclasses

import numpy as np

from .contract import classes_of


class Patched:
    def __init__(self, ground, k: int):
        self.g, self.k = ground, int(k)
        self.C0 = len(classes_of(ground))
        self.classes = tuple(dataclasses.replace(c, name=f"{c.name}#{i}") if self.k > 1 else c
                             for c in classes_of(ground) for i in range(self.k))
        self.ax = 1 + len(ground.grid.shape)  # (year, *grid, class, ...)

    def __getattr__(self, a):
        return getattr(self.g, a)

    def forcing(self, years):
        out = {}
        for key, v in self.g.forcing(years).items():
            v = np.asarray(v)
            if self.k > 1 and v.ndim > self.ax and v.shape[self.ax] == self.C0:
                v = np.repeat(v, self.k, axis=self.ax) / (self.k if key == "site_fraction" else 1)
            out[key] = v
        return out

    def accept(self, year, fields):
        """Per-stand fields go back as the mean of each stand's patches (they are of equal area)."""
        g, back = self.ax - 1, {}
        for key, v in fields.items():
            v = np.asarray(v)
            if self.k > 1 and v.ndim > g and v.shape[g] == self.C0 * self.k:
                v = v.reshape(v.shape[:g] + (self.C0, self.k) + v.shape[g + 1:]).mean(g + 1)
            back[key] = v
        self.g.accept(year, back)
