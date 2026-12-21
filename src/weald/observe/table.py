"""The standard observation table: one row per (member, stand, taxon, year).

Any model that writes this table can be scored by `weald.bench`. Quantities are per hectare of the
stand so that stands of different area can be averaged with `area_m2` as the weight.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

QUANTITIES = (
    "stems_ha",
    "ba_m2ha",
    "h_mean_m",
    "h_max_m",
    "crown_cover",
    "recruits_ha",
    "deaths_ha",
)
KEYS = ("member", "y", "x", "cls", "taxon", "year")
COLUMNS = KEYS + ("area_m2",) + QUANTITIES
DTYPES = {
    "member": "int32",
    "y": "int32",
    "x": "int32",
    "cls": "string",
    "taxon": "string",
    "year": "int32",
    "area_m2": "float64",
    **{q: "float64" for q in QUANTITIES},
}


def empty() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype=DTYPES[c]) for c in COLUMNS})


def validate(df: pd.DataFrame) -> pd.DataFrame:
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"observation table lacks {sorted(missing)}")
    return df[list(COLUMNS)].astype(DTYPES)


def from_arrays(
    obs: np.ndarray,
    area: np.ndarray,
    years: np.ndarray,
    taxa: list[str],
    classes: list[str],
    member: int = 0,
    drop_empty_area: bool = True,
) -> pd.DataFrame:
    """obs: (year, ny, nx, C, T, Q) with Q in QUANTITIES order; area: (year, ny, nx, C) m2."""
    nyr, ny, nx, nc, nt, nq = obs.shape
    assert nq == len(QUANTITIES)
    idx = np.indices((nyr, ny, nx, nc, nt)).reshape(5, -1)
    a = np.broadcast_to(area[..., None], (nyr, ny, nx, nc, nt)).reshape(-1)
    keep = a > 0 if drop_empty_area else np.ones_like(a, bool)
    flat = obs.reshape(-1, nq)
    df = pd.DataFrame(
        {
            "member": np.full(keep.sum(), member),
            "y": idx[1][keep],
            "x": idx[2][keep],
            "cls": np.asarray(classes)[idx[3][keep]],
            "taxon": np.asarray(taxa)[idx[4][keep]],
            "year": np.asarray(years)[idx[0][keep]],
            "area_m2": a[keep],
            **{q: flat[keep, i] for i, q in enumerate(QUANTITIES)},
        }
    )
    return validate(df)


def aggregate(df: pd.DataFrame, by=("member", "taxon", "year")) -> pd.DataFrame:
    """Area-weighted means of the per-hectare quantities; h_max is the maximum."""
    by = list(by)
    w = df["area_m2"]
    tmp = df.assign(**{q: df[q] * w for q in QUANTITIES if q not in ("h_max_m", "h_mean_m")})
    tmp["_hw"] = df["h_mean_m"] * df["stems_ha"] * w
    tmp["_sw"] = df["stems_ha"] * w
    g = tmp.groupby(by, observed=True)
    out = g[[q for q in QUANTITIES if q not in ("h_max_m", "h_mean_m")] + ["area_m2"]].sum()
    for q in QUANTITIES:
        if q not in ("h_max_m", "h_mean_m"):
            out[q] = out[q] / out["area_m2"].where(out["area_m2"] > 0, 1)
    out["h_mean_m"] = g["_hw"].sum() / g["_sw"].sum().where(g["_sw"].sum() > 0, 1)
    out["h_max_m"] = g["h_max_m"].max()
    return out.reset_index()


def stand_totals(df: pd.DataFrame, by=("member", "y", "x", "cls", "year")) -> pd.DataFrame:
    """Sum over taxa within a stand."""
    by = list(by)
    g = df.groupby(by, observed=True)
    out = g[["stems_ha", "ba_m2ha", "crown_cover", "recruits_ha", "deaths_ha"]].sum()
    out["area_m2"] = g["area_m2"].first()
    out["h_max_m"] = g["h_max_m"].max()
    return out.reset_index()


def write(df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    validate(df).to_parquet(path, index=False)
    return path


def read(path: str | Path) -> pd.DataFrame:
    return validate(pd.read_parquet(path))
