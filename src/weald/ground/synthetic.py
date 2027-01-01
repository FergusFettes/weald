"""SyntheticGround: designed climates and generated landforms. The sandbox ground.

Climate is a seasonal cosine per cell with optional interannual noise drawn from (seed, year), so
`forcing(years)` is a pure function of the years asked for. Soil water supplied by this ground is a
bare-ground monthly bucket refilled each winter.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from ..processes import water
from .contract import (
    CLASS_FIELDS,
    DEFAULT_CLASSES,
    Fields,
    Grid,
    SiteClass,
    tracked_draw,
)

MONTH_DAYS = 365.25 / 12
LAPSE = -0.0065  # degC per m
PET_PER_DEG = 6.5  # mm per month per degC above 0; a prior, gives ~600 mm/yr for lowland Britain
BUCKET_RELEASE = 0.5  # share of the bucket that can be drawn in one month


def monthly_tas(t_mean, t_amp):
    m = np.arange(12)
    return t_mean[..., None] - t_amp[..., None] * np.cos(2 * np.pi * (m + 0.5) / 12)


def pet_from_tas(tas):
    return PET_PER_DEG * np.maximum(tas, 0.0)


def bucket(pr, pet, awc, demand=1.0):
    """Monthly bucket from a full winter store; the month's rain is available before the store. Returns (aet, pet) summed over the year.

    pr, pet: (..., 12) mm; awc: (...) mm; demand: (...) multiplier on pet (canopy).
    """
    w = np.array(awc, dtype=float, copy=True)
    aet_sum = np.zeros_like(w)
    for m in range(12):
        aet = np.minimum(pr[..., m] + BUCKET_RELEASE * w, demand * pet[..., m])
        w = np.minimum(w + pr[..., m] - aet, awc)
        aet_sum = aet_sum + aet
    return aet_sum, (demand * pet).sum(-1)


def drivers_from_monthly(tas, pr, pet, awc):
    aet, pet_y = bucket(pr, pet, awc)
    return {
        "t_cold": tas.min(-1),
        "t_warm": tas.max(-1),
        "gdd5": (np.maximum(tas - 5.0, 0.0) * MONTH_DAYS).sum(-1),
        "moisture": np.clip(np.where(pet_y > 0, aet / np.maximum(pet_y, 1e-9), 1.0), 0.0, 1.0),
    }


def _bc(x, shape):
    return np.broadcast_to(np.asarray(x, float), shape).copy()


@dataclass
class SyntheticGround:
    """Per-cell designed climate and soil. Arrays broadcast to the grid shape.

    fraction_schedule(year) -> (ny, nx, classes) overrides site_fraction from that year, for runs
    where ground changes class.
    """

    grid: Grid
    t_mean: np.ndarray | float = 9.0
    t_amp: np.ndarray | float = 6.0
    precip: np.ndarray | float = 800.0
    soil_depth: np.ndarray | float = 1.0
    site_fraction: np.ndarray | None = None
    elevation: np.ndarray | float = 0.0
    soil_maturity: np.ndarray | float = 1000.0
    seed: int = 0
    t_sd: float = 0.0
    p_cv: float = 0.0
    fraction_schedule: Callable[[int], np.ndarray] | None = None
    classes: tuple[SiteClass, ...] = DEFAULT_CLASSES
    class_overrides: dict = field(default_factory=dict)  # field -> (ny, nx, classes)
    lat: float = 52.0  # degrees north, for Thornthwaite day length
    pet: str = "thornthwaite"  # thornthwaite | degree (PET_PER_DEG x T, the v0-v0.3 prior)
    melt: str = "forclim"  # snowmelt in the ForClim bucket: forclim | degree_days (water.thaw)
    forclim_draw: str = "stabilize"  # ForClim bucket draw rule: forclim | stabilize | full_access (water.DRAW_RULES)
    pet_form: str | None = None  # the evaporation its drought index is worked on; None: its own pet. A bench laying another index by hand names it

    def __post_init__(self):
        if self.forclim_draw not in water.DRAW_RULES:
            raise ValueError(f"unknown forclim_draw {self.forclim_draw!r}; choose from {water.DRAW_RULES}")
        if self.pet_form is None:
            self.pet_form = self.pet
        s = self.grid.shape
        for k in ("t_mean", "t_amp", "precip", "soil_depth", "elevation", "soil_maturity"):
            setattr(self, k, _bc(getattr(self, k), s))
        if self.site_fraction is None:
            f = np.zeros(s + (len(self.classes),))
            f[..., [c.name for c in self.classes].index("moist")] = 1.0
            self.site_fraction = f
        self.site_fraction = _bc(self.site_fraction, s + (len(self.classes),))
        self.received: list = []

    def static(self) -> Fields:
        return {
            "elevation": self.elevation,
            "soil_depth": self.soil_depth,
            "awc": water.AWC_PER_M * np.minimum(self.soil_depth, 1.5),
            "base_status": np.full(self.grid.shape, 0.5),
        }

    def _year_noise(self, year: int) -> tuple[float, float]:
        if self.t_sd == 0 and self.p_cv == 0:
            return 0.0, 1.0
        rng = np.random.default_rng([self.seed, 7919, year + 100000])
        dt = rng.normal(0.0, self.t_sd)
        pm = float(np.exp(rng.normal(-0.5 * self.p_cv**2, self.p_cv))) if self.p_cv else 1.0
        return dt, pm

    def _climate(self, year: int):
        dt, pm = self._year_noise(year)
        tas = monthly_tas(self.t_mean + dt, self.t_amp)
        pr = np.broadcast_to((self.precip * pm / 12.0)[..., None], tas.shape)
        if self.pet == "thornthwaite":
            pet = water.thornthwaite(tas, np.full(self.grid.shape, self.lat))
        else:
            pet = pet_from_tas(tas)
        return tas, pr, pet

    def forcing(self, years: range) -> Fields:
        draw = tracked_draw.get()
        fields = self.forcing_with_draw(years, draw or self.forclim_draw)
        if draw is not None:
            fields["tracked_aet_pet_tm"] = fields.pop("aet_pet_tm")
        return fields

    def forcing_with_draw(self, years: range, draw: str) -> Fields:
        out: dict[str, list] = {}
        awc = self.static()["awc"]
        for y in years:
            tas, pr, pet = self._climate(y)
            d = drivers_from_monthly(tas, pr, pet, awc)
            d["gdd55"] = (np.maximum(tas - water.TM_DTT, 0.0) * MONTH_DAYS).sum(-1)
            frac = self.site_fraction if self.fraction_schedule is None else self.fraction_schedule(y)
            cf = self.class_fields()
            w1, w2 = water.two_layer(pr[..., None, :], pet[..., None, :], cf["soil_depth"])
            d |= cf | {"swc_top": w1, "swc_sub": w2}
            prev = self._climate(y - 1)
            two = [np.stack([a, b], -2)[..., None, :, :] for a, b in zip(prev, (tas, pr, pet))]  # (..., 1, 2, 12)
            d["aet_pet_tm"] = water.forclim_bucket(
                two[1], two[2], two[0], water.AWC_PER_M * cf["soil_depth"], melt=self.melt, draw=draw
            )
            d |= {
                "tas": tas,
                "pr": np.array(pr),
                "pet": pet,
                "site_fraction": frac,
                "soil_maturity": self.soil_maturity,
                "canopy_loss": np.zeros(self.grid.shape),
            }
            for k, v in d.items():
                out.setdefault(k, []).append(np.asarray(v, float))
        return {k: np.stack(v) for k, v in out.items()}

    def class_fields(self) -> Fields:
        """Habitat fields per cell and class: the override if given, else the class bundle's value,
        else the cell's value."""
        cell = {"soil_depth": self.soil_depth, "base_status": np.full(self.grid.shape, 0.5),
                "flood_days": np.zeros(self.grid.shape), "scour": np.zeros(self.grid.shape)}
        out = {}
        for k in CLASS_FIELDS:
            if k in self.class_overrides:
                out[k] = np.broadcast_to(self.class_overrides[k], self.grid.shape + (len(self.classes),)).astype(float)
                continue
            cols = [cell[k] if getattr(c, k) is None else np.full(self.grid.shape, float(getattr(c, k)))
                    for c in self.classes]
            out[k] = np.stack(cols, -1)
        if "wetness" in self.class_overrides:
            out["wetness"] = np.broadcast_to(self.class_overrides["wetness"], self.grid.shape + (len(self.classes),)).astype(float)
        return out

    def accept(self, year: int, fields: Fields) -> None:
        self.received.append(year)

    # ---- designed grids -------------------------------------------------------------------------

    @classmethod
    def sites(cls, sites: list[dict], patches: int = 1, cell_m: float = 30.0, **kw) -> SyntheticGround:
        """One row per site, one column per patch (replicate stand). Each site dict sets any of
        t_mean, t_amp, precip, soil_depth, wetness (0..1 share of the wet class)."""
        n = len(sites)
        unknown = sorted({k for s_ in sites for k in s_} - {"t_mean", "t_amp", "precip", "soil_depth", "wetness", "set", "name"})  # set, name: labels
        if unknown:
            raise ValueError(f"sites: no such setting {unknown}")
        grid = Grid(n, patches, cell_m)

        def col(key, default):
            return np.array([s.get(key, default) for s in sites], float)[:, None] * np.ones((1, patches))

        frac = np.zeros((n, patches, len(DEFAULT_CLASSES)))
        wet = col("wetness", 0.0)
        frac[..., 1] = 1 - wet
        frac[..., 2] = wet
        return cls(
            grid,
            t_mean=col("t_mean", 9.0),
            t_amp=col("t_amp", 6.0),
            precip=col("precip", 800.0),
            soil_depth=col("soil_depth", 1.0),
            site_fraction=frac,
            **kw,
        )

    @classmethod
    def landform(
        cls,
        kind: str,
        n: int = 64,
        cell_m: float = 30.0,
        t_sea: float = 9.0,
        t_amp: float = 6.0,
        precip: float = 900.0,
        relief_m: float = 400.0,
        **kw,
    ) -> SyntheticGround:
        """flat, ramp (to treeline along x), catena (hillslope to a wet valley floor), valley
        (north- and south-facing sides), island (land in a sea of open water)."""
        y, x = np.mgrid[0:n, 0:n] / max(n - 1, 1)
        land = None
        aspect_dt = np.zeros((n, n))
        if kind == "flat":
            elev = np.zeros((n, n))
            wet = np.zeros((n, n))
        elif kind == "ramp":
            elev = relief_m * x * 3
            wet = np.zeros((n, n))
        elif kind == "catena":
            elev = relief_m * x**1.5
            wet = np.clip(1 - x / 0.25, 0, 1)
        elif kind == "valley":
            elev = relief_m * np.abs(2 * y - 1)
            wet = np.clip(1 - np.abs(2 * y - 1) / 0.1, 0, 1)
            aspect_dt = np.where(y < 0.5, 1.0, -1.0) * np.abs(2 * y - 1)  # south-facing side warmer
        elif kind == "island":
            r = np.hypot(x - 0.5, y - 0.5)
            land = r < 0.4
            elev = np.where(land, relief_m * (1 - r / 0.4), 0.0)
            wet = np.where(land, np.clip(1 - (0.4 - r) / 0.05, 0, 1), 0.0)
        else:
            raise ValueError(f"unknown landform {kind!r}")
        frac = np.zeros((n, n, len(DEFAULT_CLASSES)))
        frac[..., 0] = np.clip(elev / max(relief_m, 1) - 0.2, 0, 1) * (1 - wet)
        frac[..., 2] = wet * 0.8
        frac[..., 3] = wet * 0.2
        frac[..., 1] = 1 - frac[..., [0, 2, 3]].sum(-1)
        if land is not None:
            frac[~land] = 0.0
            frac[~land, 4] = 1.0
        return cls(
            Grid(n, n, cell_m, land=land),
            t_mean=t_sea + LAPSE * elev + aspect_dt,
            t_amp=t_amp,
            precip=precip * (1 + elev / 2000),
            soil_depth=np.clip(1.2 - elev / 600, 0.2, 1.2),
            site_fraction=frac,
            elevation=elev,
            **kw,
        )


def pine_seedbed(short_heather, dry, *, mean, background):
    """Pine est_scale by cell. Hold the unweighted mean across equal areas.

    Supply fixed boolean maps. Only short heather on dry ground gets the
    excess over background. Seed landing is independent of this allocation,
    so realised entry need not have the same mean as a uniform control.
    """
    short, drained = np.asarray(short_heather), np.asarray(dry)
    if short.shape != drained.shape or short.dtype != bool or drained.dtype != bool:
        raise ValueError("expected matching boolean maps of short heather and dry soil")
    if not (0 <= background <= mean < np.inf):
        raise ValueError("need finite mean >= background >= 0")
    good = short & drained
    if not good.any():
        if mean != background:
            raise ValueError("no suitable pine seedbed for excess entry")
        return np.full(good.shape, mean, dtype=float)
    return background + good * ((mean - background) / good.mean())
