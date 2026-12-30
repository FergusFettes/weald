"""The ground contract: a tile is a grid plus fields; weald sees ground only through `Ground`."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True)
class SiteClass:
    """A named bundle of ground values: the defaults for every stand of the class. The tile can
    override any of them per cell and class (slow/{field}[class]). A tile names its own classes,
    so rare ones (a riparian strip at 1 % of a cell) need no change to weald.

    wetness: waterlogging, 0 free draining to 1 saturated. treeless: holds no trees (open water).
    flood_days: days a year under flood water. base_status: 0 acid to 1 base rich. soil_depth: m.
    scour: probability a year that a flood or bank collapse clears the stand. None: the cell's value.
    """

    name: str
    wetness: float = 0.0
    treeless: bool = False
    flood_days: float = 0.0
    base_status: float | None = None
    soil_depth: float | None = None
    scour: float = 0.0


CLASS_FIELDS = ("soil_depth", "base_status", "flood_days", "scour")
# optional per cell and class; the class value when the ground does not supply it
OPTIONAL_CLASS_FIELDS = ("wetness",)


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

# Scope the runner's request to one forcing call, including wrappers and their locks.
# A ground that can honour it returns the two-year index under a distinct key.
tracked_draw: ContextVar[str | None] = ContextVar("tracked_draw", default=None)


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
    # optional: yearly: bool, True when forcing(y) depends on what accept(y - 1) handed back; the runner then needs chunk=1
    # optional: block: int, the years between meetings of a ground that reads what accept hands back; like yearly, it needs observe="stand"

    def static(self) -> Fields: ...

    def forcing(self, years: range) -> Fields: ...

    # crown_cover (ny, nx, C), of the last year of each chunk; no fields when the config observes rows or the domain
    def accept(self, year: int, fields: Fields) -> None: ...


# Field registry: name -> (unit, kind, shape after the grid axes). kind: static | slow | climate.
FIELDS: dict[str, tuple[str, str, str]] = {
    "elevation": ("m", "static", ""),
    "soil_depth": ("m", "static", ""),
    "awc": ("mm", "static", ""),
    "base_status": ("0-1", "static", ""),
    "site_fraction": ("0-1", "slow", "class"),
    "soil_depth[class]": ("m", "slow", "class"),
    "base_status[class]": ("0-1", "slow", "class"),
    "flood_days[class]": ("d/yr", "slow", "class"),
    "scour[class]": ("1/yr", "slow", "class"),
    "wetness[class]": ("0-1", "slow", "class"),
    "swc_top": ("mm", "climate", "class, month"),
    "water_depth": ("m", "climate", "class, month"),
    "soil_food": ("0-5", "slow", "class"),  # optional: Bulletin 124's soil food, 0 very poor to 4 very rich, 5 carbonate: a name, so never averaged over cells
    "n_avail": ("kg N/ha/yr", "soil", "class"),
    "swc_sub": ("mm", "climate", "class, month"),
    "t_cold": ("degC", "climate", ""),
    "t_warm": ("degC", "climate", ""),
    "gdd5": ("degC d", "climate", ""),
    "gdd55": ("degC d", "climate", ""),
    "aet_pet_tm": ("0-1", "climate", "class"),
    "moisture": ("0-1", "climate", ""),
    "tas": ("degC", "climate", "month"),
    "pr": ("mm", "climate", "month"),
    "pet": ("mm", "climate", "month"),
    "est_scale": ("1", "climate", "class, taxon"),
    "tx_flower": ("degC", "climate", ""),  # optional: mean daily maximum of July and August, for seed_warmth="pigott"  # optional multiplier on establishment, taxa in library order
    "browsed": ("1/yr", "climate", "class, taxon"),  # optional: share of stems within reach killed by browsing this year, taxa in library order
    "browse_lost": ("0-1", "climate", "class, taxon"),
    "seedling_bitten": ("0-1", "climate", "class, taxon, seedling class"),  # optional, under seedling_stage: share of a year's seedling growth bitten off, by 0.1 m class
    "seedling_killed": ("1/yr", "climate", "class, taxon, seedling class"),  # optional, under seedling_stage: share of seedlings killed by browsing  # optional: share of this year's growth browsed off stems within reach
    "browse_h": ("m", "climate", "class"),  # optional: the browsers' reach; Config.browse_h when absent
    "soil_maturity": ("yr", "slow", ""),
    "canopy_loss": ("fraction", "climate", ""),
    "seed_in": ("seeds/m2/yr", "climate", "taxon"),  # optional: seed arriving from outside the domain, taxa in library order
    "seed_near": ("seeds/m2/yr", "climate", "taxon"),  # optional: neighbour blocks' seed in a year that sets seed, gated here
    "rsds": ("MJ/m2/day", "climate", ""),  # optional: the year's mean sunshine on a level surface, for growth_budget light (not landsim's W/m2)
    "gust": ("m/s", "climate", "class"),  # optional: the year's strongest 3-s gust at 10 m over open ground, for storms
    "gust_50": ("m/s", "slow", "class"),  # optional: the place's 50-year gust, for storm_adapt
    "creg_soil": ("ratio", "slow", "class"),  # anchorage relative to group A on the ungleyed share (rates.CREG_SOIL)
    "gleyed": ("0-1", "slow", "class"),  # optional: share of the ground gleyed, where stems hold as on rates.CREG_SOIL["B"] in a storm
}

# Fields each ownership choice needs from the ground when the variable is supplied.
# In forcing, the class-resolved habitat fields keep their names and gain a class axis.
SUPPLIED_FIELDS = {"water": ("swc_top", "swc_sub", "moisture"), "soil": ("soil_maturity",)}
TRACKED_FIELDS = {"water": ("pr", "pet"), "soil": ()}


@dataclass
class Ownership:
    soil: str = "tracked"
    water: str = "supplied"
    index: str | None = None  # "forclim": supplied water is the index aet_pet_tm[class] alone

    def __post_init__(self):
        for k in ("soil", "water"):
            if getattr(self, k) not in ("tracked", "supplied"):
                raise ValueError(f"ground.{k} must be tracked or supplied, not {getattr(self, k)!r}")

    def required_fields(self) -> set[str]:
        need = {"site_fraction", "t_cold", "t_warm", "gdd5", "tas", "pet", "pr", "soil_depth"}
        for k in ("soil", "water"):
            table = SUPPLIED_FIELDS if getattr(self, k) == "supplied" else TRACKED_FIELDS
            need |= set(table[k])
        if self.water == "supplied" and self.index == "forclim":
            need = (need - set(SUPPLIED_FIELDS["water"])) | {"aet_pet_tm"}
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
    def pet_form(self):
        return getattr(self.inner, "pet_form", None)

    @property
    def grid(self) -> Grid:
        return self.inner.grid

    def static(self) -> Fields:
        return self.inner.static()

    def forcing(self, years: range) -> Fields:
        return self.inner.forcing(years)

    def accept(self, year: int, fields: Fields) -> None:
        self.received.append((year, {k: np.asarray(v) for k, v in fields.items()}))
