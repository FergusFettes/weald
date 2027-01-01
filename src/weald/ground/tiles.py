"""TileGround: a box read from a wold tile store (format wold-tiles/2), without importing wold.

The store holds one average year; it repeats. Every fallback and every `confidence: prior` field used is
listed in `used`, so a run can say what its ground rests on.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..processes import water
from .contract import Fields, Grid, SiteClass, tracked_draw
from .synthetic import MONTH_DAYS, drivers_from_monthly

FORMAT = "wold-tiles/2"
WETNESS = {"class": None, "cell": "wetness[class]", "rescaled": "wetness_rescaled[class]"}
CLASS_KEYS = ("name", "wetness", "treeless", "flood_days", "soil_depth", "scour")


def read_box(root: str | Path, bounds, profile: str = "open") -> tuple[dict, dict]:
    """Fields of the cells inside bounds [xmin, ymin, xmax, ymax] (snapped outward to the store's cells), and the
    manifest with `box`: rows, cols and lattice of the box."""
    import tifffile

    root = Path(root) / profile
    m = json.loads((root / "manifest.json").read_text())
    if m["format"] != FORMAT:
        raise ValueError(f"{root}: format {m['format']!r}, weald reads {FORMAT!r}")
    res, (X0, _, _, Y1) = m["res"], m["bounds"]
    c0, c1 = int(np.floor((bounds[0] - X0) / res)), int(np.ceil((bounds[2] - X0) / res))
    r0, r1 = int(np.floor((Y1 - bounds[3]) / res)), int(np.ceil((Y1 - bounds[1]) / res))
    c0, r0 = max(c0, 0), max(r0, 0)
    c1, r1 = min(c1, m["shape"][1]), min(r1, m["shape"][0])
    if c1 <= c0 or r1 <= r0:
        raise ValueError(f"box {bounds} is outside the store {m['bounds']}")
    fields: dict[str, np.ndarray] = {}
    for group, bands in m["groups"].items():
        out = np.full((len(bands), r1 - r0, c1 - c0), np.nan, np.float32)
        for b in m["blocks"]:
            if b["group"] != group:
                continue
            bx0, by0, bx1, by1 = b["bounds"]
            br0, bc0 = round((Y1 - by1) / res), round((bx0 - X0) / res)
            br1, bc1 = round((Y1 - by0) / res), round((bx1 - X0) / res)
            ir0, ir1, ic0, ic1 = max(r0, br0), min(r1, br1), max(c0, bc0), min(c1, bc1)
            if ir1 <= ir0 or ic1 <= ic0:
                continue
            a = tifffile.imread(root / b["path"])
            a = a.reshape((-1,) + a.shape[-2:]) if a.ndim == 3 else a[None]
            out[:, ir0 - r0:ir1 - r0, ic0 - c0:ic1 - c0] = a[:, ir0 - br0:ir1 - br0, ic0 - bc0:ic1 - bc0]
        for i, band in enumerate(bands):
            fields.setdefault(band["field"], []).append((band["index"], out[i]))
    arrays = {}
    for k, parts in fields.items():
        arrays[k] = parts[0][1] if parts[0][0] is None else np.stack([a for _, a in sorted(parts, key=lambda t: t[0])], -1)
    lat = m["lattice"]
    m["box"] = {"rows": (r0, r1), "cols": (c0, c1), "y0": lat["y0"] + r0, "x0": lat["x0"] + c0,
                "NY": lat["NY"], "NX": lat["NX"], "bounds": [X0 + c0 * res, Y1 - r1 * res, X0 + c1 * res, Y1 - r0 * res]}
    return arrays, m


@dataclass
class TileGround:
    """wetness: class (the class bundle's value), cell (wetness[class]) or rescaled (wetness_rescaled[class]).
    habitats: mosaic (the store's classes) or tile (one land class per cell holding the area-weighted means of
    the land classes, plus water). fallbacks: field -> value for a field that is missing or has gaps on land;
    without one, such a field is an error."""

    pet_form = "runs"  # the drought index is worked on wold's own evaporation

    root: str | Path
    bounds: tuple
    profile: str = "open"
    wetness: str = "class"
    habitats: str = "mosaic"
    fallbacks: dict = field(default_factory=dict)
    soil_maturity: float = 1000.0
    forclim_draw: str = "stabilize"

    def __post_init__(self):
        if self.forclim_draw not in water.DRAW_RULES:
            raise ValueError(f"unknown forclim_draw {self.forclim_draw!r}; choose from {water.DRAW_RULES}")
        if self.wetness not in WETNESS:
            raise ValueError(f"wetness must be one of {list(WETNESS)}")
        if self.habitats not in ("mosaic", "tile"):
            raise ValueError("habitats must be mosaic or tile")
        f, m = read_box(self.root, self.bounds, self.profile)
        self.manifest = m
        land = f["land_fraction"] >= 0.5
        box = m["box"]
        self.grid = Grid(*land.shape, m["res"], land=land, y0=box["y0"], x0=box["x0"], NY=box["NY"], NX=box["NX"])
        # The store supplies neither field. Record the model's priors without
        # fabricating arrays that would bypass the wet_slope guard.
        self.used = {"fallbacks": {}, "priors": [], "stand_ins": {"water_depth": "99 m", "gleyed": 0}}
        need = ["elevation", "soil_depth", "base_status", "tas", "pr", "pet", "site_fraction[class]",
                "soil_depth[class]", "base_status[class]"]
        if WETNESS[self.wetness]:
            need.append(WETNESS[self.wetness])
        self.f = {k: self._field(f, k, land) for k in need}
        for k in need:
            if m["fields"].get(k, {}).get("confidence") == "prior":
                self.used["priors"].append(k)
        classes = tuple(SiteClass(**{k: c[k] for k in CLASS_KEYS}) for c in m["classes"])
        self.used["priors"].append("class bundles (flood_days, scour, wetness): manifest habitat_params")
        frac = np.where(land[..., None], self.f["site_fraction[class]"], 0.0)
        iw = [c.name for c in classes].index("water")
        frac[~land, iw] = 1.0
        frac = frac / frac.sum(-1, keepdims=True)
        per = {"soil_depth": self.f["soil_depth[class]"], "base_status": self.f["base_status[class]"],
               "flood_days": np.broadcast_to([c.flood_days for c in classes], frac.shape),
               "scour": np.broadcast_to([c.scour for c in classes], frac.shape),
               "wetness": (self.f[WETNESS[self.wetness]] if WETNESS[self.wetness]
                           else np.broadcast_to([c.wetness for c in classes], frac.shape))}
        per["wetness"] = np.where(np.asarray([c.treeless for c in classes]), [c.wetness for c in classes],
                                  per["wetness"])
        if self.habitats == "tile":
            lw = frac * (1 - np.asarray([c.treeless for c in classes], float))
            lsum = lw.sum(-1, keepdims=True)
            wts = np.where(lsum > 0, lw / np.maximum(lsum, 1e-12), 0.0)
            mean = {k: (np.asarray(v, float) * wts).sum(-1) for k, v in per.items()}
            water_c = classes[iw]
            classes = (water_c, SiteClass("land", float(np.nan_to_num(mean["wetness"][land].mean()))))
            frac = np.stack([frac[..., iw], lsum[..., 0]], -1)
            per = {k: np.stack([np.full(land.shape, float(getattr(water_c, k) or 0.0)) if k != "soil_depth"
                                else self.f["soil_depth"], mean[k]], -1) for k in per}
        self.classes = classes
        self.frac = frac
        self.per = {k: np.asarray(v, float) for k, v in per.items()}
        if self.wetness == "class" and self.habitats == "mosaic":
            del self.per["wetness"]  # the class value, read by the model itself

    def _field(self, f, k, land):
        st = self.manifest["fields"].get(k, {}).get("status", "missing")
        v = f.get(k)
        gaps = v is None or st == "missing" or bool(np.isnan(v[land]).any())
        if gaps:
            if k not in self.fallbacks:
                raise ValueError(f"field {k!r} is {st} on land in this box; name a fallback to run")
            fb = self.fallbacks[k]
            self.used["fallbacks"][k] = fb
            shape = land.shape + (v.shape[land.ndim:] if v is not None else (len(self.manifest["classes"]),) if k.endswith("[class]") else ())
            v = np.full(shape, fb, np.float32) if v is None else np.where(np.isnan(v), fb, v)
        return np.nan_to_num(np.asarray(v, float), nan=0.0)

    def static(self) -> Fields:
        d = self.f["soil_depth"]
        return {"elevation": self.f["elevation"], "soil_depth": d,
                "awc": water.AWC_PER_M * np.minimum(d, 1.5), "base_status": self.f["base_status"]}

    def _year(self, draw: str | None = None) -> Fields:
        if draw is None:
            draw = self.forclim_draw
        # Keep edits to the supplied index (Humber riverbanks) across draw changes.
        if not hasattr(self, "_cache"):
            self._cache = {}
        if draw in self._cache:
            return self._cache[draw]
        tas, pr, pet = self.f["tas"], self.f["pr"], self.f["pet"]
        d = drivers_from_monthly(tas, pr, pet, self.static()["awc"])
        d["gdd55"] = (np.maximum(tas - water.TM_DTT, 0.0) * MONTH_DAYS).sum(-1)
        depth = self.per["soil_depth"]
        w1, w2 = water.two_layer(pr[..., None, :], pet[..., None, :], depth)
        two = [np.stack([a, a], -2)[..., None, :, :] for a in (tas, pr, pet)]
        d["aet_pet_tm"] = water.forclim_bucket(
            two[1], two[2], two[0], water.AWC_PER_M * depth, draw=draw
        )
        d |= self.per | {"swc_top": w1, "swc_sub": w2, "tas": tas, "pr": pr, "pet": pet,
                         "site_fraction": self.frac, "soil_maturity": np.full(self.grid.shape, self.soil_maturity),
                         "canopy_loss": np.zeros(self.grid.shape)}
        self._cache[draw] = {k: np.asarray(v, float) for k, v in d.items()}
        return self._cache[draw]

    def forcing(self, years: range) -> Fields:
        draw = tracked_draw.get()
        fields = self.forcing_with_draw(years, draw or self.forclim_draw)
        if draw is not None:
            fields["tracked_aet_pet_tm"] = fields.pop("aet_pet_tm")
        return fields

    def forcing_with_draw(self, years: range, draw: str) -> Fields:
        return {k: np.broadcast_to(v, (len(years),) + v.shape).copy() for k, v in self._year(draw).items()}

    def accept(self, year: int, fields: Fields) -> None:
        pass
