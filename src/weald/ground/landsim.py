"""landsim's saved ground as a weald ground: its 1 km store, its century climate caches and its water run (run50).

Reads files only; landsim is not imported. Years count from the start, year 0 = 11,700 BP; each year takes the century
at or before it (as landsim's water.export.frame). Coarse by design:
- climate: the century cache's gdd5, coldest and warmest month and Priestley-Taylor alpha (AET/PET, as ForClim's
  drought index); monthly temperature is a sine between the coldest and warmest month, rain today's monthly field,
  PET Thornthwaite's. Use with gdd_scale="gdd5", whose gdd_min is the library's.
- site classes (dry, moist, wet, peat, water): water is open water, and all of a cell under sea or ice; peat the wet
  share of bog cells; wet the wet share of fen, carr, marsh and saltmarsh cells, and the floodplain; the rest is dry or
  moist by the summer water table.
- water depth by class: the summer water table, no seasons; flood days on the wet class from flood months.
"""

from __future__ import annotations

import json
import tarfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. processes import water
from .contract import DEFAULT_CLASSES, Fields, Grid
from .synthetic import monthly_tas

START_BP = 11700
NY, NX = 1300, 1100
BOGS = (2, 3)  # raised_bog, blanket_bog
FENS = (1, 4, 5, 6)  # fen, carr, marsh, saltmarsh
SEA = 255
EDGE_SEED = 1.0  # seeds/m2/yr on a continental edge cell once its taxon's date has come; as seed_rain, a prior
DRY_WT = (0.5, 1.5)  # m: summer water table at which the rest of a cell turns from moist to dry; prior


def unpack_run50(tar: Path, out: Path) -> Path:
    """Unpack landsim's water__run50.zarr.tar to out (once), leaving out the macOS ._ entries; returns the zarr path."""
    z = out / "water" / "run50.zarr"
    if not z.exists():
        with tarfile.open(tar) as t:
            t.extractall(out, members=[m for m in t.getmembers() if not Path(m.name).name.startswith("._")], filter="data")
    return z


def _decode(a, sl):
    x = np.asarray(a[sl]).astype(np.float32)
    at = a.attrs
    nd = at.get("nodata")
    bad = np.isnan(x) if nd is None or (isinstance(nd, float) and np.isnan(nd)) else x == nd
    x = x * at.get("scale", 1.0) + at.get("offset", 0.0)
    x[bad] = np.nan
    return x


@dataclass
class LandsimGround:
    """A window (y0, x0, ny, nx) of landsim's 1300 x 1100 grid. store, caches and run50 are paths to the store zarr,
    the delta-hadcm3 century caches and the unpacked run50 zarr."""

    pet_form = "landsim"  # landsim's alpha: no line's slopes were fitted on it

    store: Path
    caches: Path
    run50: Path
    y0: int = 0
    x0: int = 0
    ny: int = NY
    nx: int = NX
    lat: float = 54.0
    classes: tuple = DEFAULT_CLASSES
    edges: Path | None = None  # json of each taxon's south and east opening dates (BP); masks beside it, <name>_masks.npz
    taxa: tuple = ()  # the run's taxa, library order, for seed from the edges
    edge_seed: float = EDGE_SEED
    seed_add: np.ndarray | None = None  # (ny, nx, T) seeds/m2/yr from outside the window, every year (far founders)
    seed_near: np.ndarray | None = None  # (ny, nx, T) neighbour blocks' seed in a seed year, gated by the cell's own
    _cache: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        import zarr

        self.sl = (slice(self.y0, self.y0 + self.ny), slice(self.x0, self.x0 + self.nx))
        self.g = zarr.open_group(str(self.store), mode="r")
        self.w = zarr.open_group(str(self.run50), mode="r")
        self.bps = np.asarray(self.w.attrs["years_bp"]).astype(int)
        wt = np.asarray(self.w["wetland_type"][(slice(None),) + self.sl])
        land = (wt != SEA).any(0)
        self.grid = Grid(self.ny, self.nx, 1000.0, land=land, y0=self.y0, x0=self.x0, NY=NY, NX=NX)
        self.pr_month = np.nan_to_num(_decode(self.g["forcing/pr"], (slice(None),) + self.sl), nan=60.0).transpose(1, 2, 0)
        sd = _decode(self.g["slow/soil_depth"], self.sl) / 100.0
        self.soil_depth = np.clip(np.nan_to_num(sd, nan=0.5), 0.1, 3.0)
        bs = _decode(self.g["static/base_status"], self.sl)
        self.base_status = np.nan_to_num(bs, nan=0.5)
        self.edge_mask = self.edge_bp = None
        if self.edges is not None:
            e = json.loads(Path(self.edges).read_text())
            m = np.load(str(self.edges).replace(".json", "_masks.npz"))
            self.edge_mask = np.stack([m["south"][self.sl], m["east"][self.sl]], -1).astype(np.float32)  # (ny, nx, 2)
            when = dict(zip(e["taxa"], e["south_east_bp"]))
            self.edge_bp = np.array([when.get(t, [-1e9, -1e9]) for t in self.taxa], np.float32)  # (T, 2); absent: never

    @property
    def yearly(self) -> bool:
        return False

    def static(self) -> Fields:
        return {"elevation": np.nan_to_num(_decode(self.g["static/elevation"], self.sl)), "soil_depth": self.soil_depth,
                "awc": water.AWC_PER_M * np.minimum(self.soil_depth, 1.5), "base_status": self.base_status}

    def _bp(self, year: int) -> int:
        return START_BP - year

    def _read(self, bp: int):
        try:
            z = np.load(Path(self.caches) / f"{bp}.npz")
            return {k: np.nan_to_num(z[k][self.sl].astype(np.float32)) for k in ("gdd5", "tc", "tw", "alpha")}
        except (OSError, ValueError, KeyError, zipfile.BadZipFile):
            return None

    def _climate_at(self, c: int) -> dict:
        """The century's cache, else a straight line between the nearest readable caches either side."""
        have = sorted(int(p.stem) for p in Path(self.caches).glob("*.npz") if p.stem.isdigit())
        if c in have and (x := self._read(c)) is not None:
            return x
        newer = [b for b in have if b < c][::-1]
        a = next(((b, x) for b in sorted(b for b in have if b > c) if (x := self._read(b)) is not None), None)
        n = next(((b, x) for b in newer if (x := self._read(b)) is not None), None)
        if a is None or n is None:
            if (a or n) is None:
                raise FileNotFoundError(f"no readable climate cache in {self.caches}")
            return (a or n)[1]
        w = (a[0] - c) / (a[0] - n[0])
        return {k: (1 - w) * a[1][k] + w * n[1][k] for k in a[1]}

    def _century(self, bp: int) -> dict:
        c = int(max(0, min(START_BP, (bp + 99) // 100 * 100)))  # the century at or before the year, in time
        if c not in self._cache:
            self._cache.clear()
            clim = self._climate_at(c)
            i = int(np.argmin(np.abs(self.bps - c)))
            r = {k: np.asarray(self.w[k][(i,) + self.sl]) for k in ("wetland_type", "open_water", "wet_fraction",
                                                                      "floodplain", "water_table_depth", "flood_months")}
            self._cache[c] = clim | self._ground(r)
        return self._cache[c]

    def _ground(self, r) -> dict:
        sea = r["wetland_type"] == SEA
        ow = np.where(sea, 1.0, r["open_water"] / 250.0)
        wf = r["wet_fraction"] / 250.0
        fp = r["floodplain"] / 250.0
        peat = np.where(np.isin(r["wetland_type"], BOGS), wf, 0.0)
        wet = np.where(np.isin(r["wetland_type"], FENS), wf, 0.0) + fp
        peat = np.minimum(peat, 1 - ow)
        wet = np.minimum(wet, 1 - ow - peat)
        rest = 1 - ow - peat - wet
        wt = np.clip(np.where(sea, 0.0, r["water_table_depth"] / 100.0), -1.0, 10.0)
        dry = rest * np.clip((wt - DRY_WT[0]) / (DRY_WT[1] - DRY_WT[0]), 0, 1)
        frac = np.stack([dry, rest - dry, wet, peat, ow], -1).clip(0, 1)
        frac = frac / np.maximum(frac.sum(-1, keepdims=True), 1e-9)
        depth = np.stack([np.maximum(wt, 1.5), np.maximum(wt, 0.5), np.minimum(wt, 0.3), np.minimum(wt, 0.1), np.zeros_like(wt)], -1)
        flood = np.zeros(wt.shape + (5,))
        flood[..., 2] = 30.4 * r["flood_months"]
        return {"site_fraction": frac, "water_depth": np.broadcast_to(depth[..., None], depth.shape + (12,)), "flood_days": flood}

    def class_fields(self) -> Fields:
        c = self._century(self._bp(0))
        C = len(self.classes)
        return {"soil_depth": np.broadcast_to(self.soil_depth[..., None], self.grid.shape + (C,)).copy(),
                "base_status": np.broadcast_to(self.base_status[..., None], self.grid.shape + (C,)).copy(),
                "flood_days": c["flood_days"], "scour": np.zeros(self.grid.shape + (C,))}

    def forcing(self, years: range) -> Fields:
        out: dict[str, list] = {}
        C = len(self.classes)
        for y in years:
            c = self._century(self._bp(y))
            tas = monthly_tas((c["tc"] + c["tw"]) / 2, (c["tw"] - c["tc"]) / 2)
            pet = water.thornthwaite(tas, np.full(self.grid.shape, self.lat))
            d = {"t_cold": c["tc"], "t_warm": c["tw"], "gdd5": c["gdd5"], "tas": tas, "pr": self.pr_month, "pet": pet,
                 "aet_pet_tm": np.broadcast_to(np.clip(c["alpha"], 0, 1)[..., None], self.grid.shape + (C,)),
                 "site_fraction": c["site_fraction"], "water_depth": c["water_depth"], "flood_days": c["flood_days"],
                 "soil_depth": np.broadcast_to(self.soil_depth[..., None], self.grid.shape + (C,)),
                 "base_status": np.broadcast_to(self.base_status[..., None], self.grid.shape + (C,)),
                 "scour": np.zeros(self.grid.shape + (C,)), "soil_maturity": np.full(self.grid.shape, 1000.0),
                 "canopy_loss": np.zeros(self.grid.shape)}
            if self.edge_mask is not None or self.seed_add is not None:
                d["seed_in"] = np.zeros(self.grid.shape + (len(self.taxa),), np.float32)
            if self.edge_mask is not None:
                open_ = (self._bp(y) <= self.edge_bp).astype(np.float32)  # (T, 2)
                d["seed_in"] += self.edge_seed * np.einsum("yxe,te->yxt", self.edge_mask, open_)
            if self.seed_add is not None:
                d["seed_in"] += self.seed_add
            if self.seed_near is not None:
                d["seed_near"] = self.seed_near
            for k, v in d.items():
                out.setdefault(k, []).append(np.asarray(v, np.float32))
        return {k: np.stack(v) for k, v in out.items()}

    def accept(self, year: int, fields: Fields) -> None:
        pass
