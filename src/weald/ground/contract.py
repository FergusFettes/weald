"""The ground contract: a tile is a grid plus fields; weald sees ground only through `Ground`."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np



@dataclass(frozen=True)
class SiteClass:
    """A named bundle of ground values shared by every stand of the class. A tile names its own
    classes, so rare ones (a riparian strip at 1 % of a cell) need no change to weald.

    wetness: waterlogging, 0 free draining to 1 saturated. treeless: holds no trees (open water)."""

    name: str
    wetness: float = 0.0
    treeless: bool = False


DEFAULT_CLASSES = (
    SiteClass("dry", 0.0),
    SiteClass("moist", 0.2),
    SiteClass("wet", 0.7),
    SiteClass("peat", 1.0),
    SiteClass("water", 1.0, treeless=True),
)
SITE_CLASSES = tuple(c.name for c in DEFAULT_CLASSES)


def classes_of(ground) -> tuple[SiteClass, ...]:
    """The ground's site classes, in the order of site_fraction's last axis."""
    return tuple(getattr(ground, "classes", None) or DEFAULT_CLASSES)

Fields = dict[str, np.ndarray]


@dataclass(frozen=True)
class Grid:
    """A regular metre grid. (y0, x0, NY, NX) place it on a parent lattice, so random draws keyed by
    global cell are the same whether a domain is run whole or in tiles."""

    ny: int
    nx: int
    cell_m: float
    land: np.ndarray | None = None
    halo: int = 0
    y0: int = 0
    x0: int = 0
    NY: int | None = None
    NX: int | None = None

    @property
    def shape(self) -> tuple[int, int]:
        return (self.ny, self.nx)

    @property
    def cell_area(self) -> float:
        return self.cell_m * self.cell_m

    def global_cells(self) -> np.ndarray:
        """(ny, nx) flat cell ids on the parent lattice."""
        NX = self.NX or self.nx
        y = np.arange(self.ny)[:, None] + self.y0
        x = np.arange(self.nx)[None, :] + self.x0
        return (y * NX + x).astype(np.uint32)

    def land_mask(self) -> np.ndarray:
        return np.ones(self.shape, bool) if self.land is None else np.asarray(self.land, bool)


@runtime_checkable
class Ground(Protocol):
    grid: Grid

    # optional: classes: tuple[SiteClass, ...] (DEFAULT_CLASSES when absent)

    def static(self) -> Fields: ...

    def forcing(self, years: range) -> Fields: ...

    def accept(self, year: int, fields: Fields) -> None: ...


# Field registry: name -> (unit, kind, shape after the grid axes). kind: static | slow | climate.
FIELDS: dict[str, tuple[str, str, str]] = {
    "elevation": ("m", "static", ""),
    "soil_depth": ("m", "static", ""),
    "awc": ("mm", "static", ""),
    "base_status": ("0-1", "static", ""),
    "site_fraction": ("0-1", "slow", "class"),
    "t_cold": ("degC", "climate", ""),
    "t_warm": ("degC", "climate", ""),
    "gdd5": ("degC d", "climate", ""),
    "moisture": ("0-1", "climate", ""),
    "tas": ("degC", "climate", "month"),
    "pr": ("mm", "climate", "month"),
    "pet": ("mm", "climate", "month"),
    "soil_maturity": ("yr", "slow", ""),
    "canopy_loss": ("fraction", "climate", ""),
}

# Fields each ownership choice needs from the ground when the variable is supplied.
SUPPLIED_FIELDS = {"water": ("moisture",), "soil": ("soil_maturity",)}
TRACKED_FIELDS = {"water": ("tas", "pr", "pet", "awc"), "soil": ()}


@dataclass
class Ownership:
    soil: str = "tracked"
    water: str = "supplied"

    def __post_init__(self):
        for k in ("soil", "water"):
            if getattr(self, k) not in ("tracked", "supplied"):
                raise ValueError(f"ground.{k} must be tracked or supplied, not {getattr(self, k)!r}")

    def required_fields(self) -> set[str]:
        need = {"site_fraction", "t_cold", "t_warm", "gdd5"}
        for k in ("soil", "water"):
            table = SUPPLIED_FIELDS if getattr(self, k) == "supplied" else TRACKED_FIELDS
            need |= set(table[k])
        return need


def check_ground(ground: Ground, own: Ownership, years: range) -> None:
    """A supplied variable missing from the tile is an error at start."""
    have = set(ground.static()) | set(ground.forcing(range(years.start, years.start + 1)))
    missing = own.required_fields() - have
    if missing:
        raise ValueError(f"ground does not supply {sorted(missing)} needed by ownership {own}")


@dataclass
class RecordingGround:
    """Wraps a ground and keeps what the trees send back (for tests and coupling checks)."""

    inner: Ground
    received: list = field(default_factory=list)

    @property
    def grid(self) -> Grid:
        return self.inner.grid

    def static(self) -> Fields:
        return self.inner.static()

    def forcing(self, years: range) -> Fields:
        return self.inner.forcing(years)

    def accept(self, year: int, fields: Fields) -> None:
        self.received.append((year, {k: np.asarray(v) for k, v in fields.items()}))
