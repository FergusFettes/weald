"""A ground whose every stand is split into K equal parts, each a stand of its own (its own trees, light and draws), so
a large cell can hold patches of different age. The model is unchanged: the parts are classes, K times as many."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .contract import FIELDS, Fields, Grid, classes_of

AREAS = ("site_fraction",)  # split among the parts; every other class field is copied to each


def _class_axis(name: str) -> bool:
    if name == "tracked_aet_pet_tm":
        name = "aet_pet_tm"
    for key in (name, f"{name}[class]"):
        if key in FIELDS and FIELDS[key][2].startswith("class"):
            return True
    return False


@dataclass
class PartedGround:
    inner: object
    parts: int = 4

    def __post_init__(self):
        if self.parts < 1:
            raise ValueError("parts must be at least 1")
        self.classes = tuple(replace(c, name=f"{c.name}.{i}") for c in classes_of(self.inner) for i in range(self.parts))
        self.yearly = getattr(self.inner, "yearly", False)
        self.block = getattr(self.inner, "block", None)
        self.pet_form = getattr(self.inner, "pet_form", None)

    @property
    def grid(self) -> Grid:
        return self.inner.grid

    def _split(self, fields: Fields, lead: int) -> Fields:
        out = {}
        for k, v in fields.items():
            v = np.asarray(v)
            ax = lead + len(self.grid.shape)
            if _class_axis(k) and v.ndim > ax:
                v = np.repeat(v, self.parts, axis=ax)
                if k in AREAS:
                    v = v / self.parts
            out[k] = v
        return out

    def static(self) -> Fields:
        return self._split(self.inner.static(), 0)

    def forcing(self, years: range) -> Fields:
        return self._split(self.inner.forcing(years), 1)

    def accept(self, year: int, fields: Fields) -> None:
        """Per-stand fields go back as the mean of each stand's parts (they are of equal area)."""
        g, C = len(self.grid.shape), len(classes_of(self.inner))
        back = {}
        for k, v in fields.items():
            v = np.asarray(v)
            if v.ndim > g and v.shape[g] == C * self.parts:
                v = v.reshape(v.shape[:g] + (C, self.parts) + v.shape[g + 1:]).mean(g + 1)
            back[k] = v
        self.inner.accept(year, back)
