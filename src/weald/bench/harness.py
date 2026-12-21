"""Score an observation table against pattern targets. The harness never sees a model object.

Each target reduces the table to one value and compares it with a plausible range. Points follow
Huber's rule (+1 in range, -10 far out, 0 otherwise) beside a plain count of targets met; `score` is
that count, so a model that grows nothing meets no target and scores zero.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..observe import table as obs


@dataclass(frozen=True)
class Target:
    name: str
    quantity: str  # an observation quantity, or "dominant" for the taxon with most basal area
    lo: float | None = None
    hi: float | None = None
    allowed: tuple[str, ...] = ()  # for dominant
    where: dict = field(default_factory=dict)  # column -> value or list of values
    last_years: int = 100
    src: str = "prior"


def _select(df: pd.DataFrame, where: dict) -> pd.DataFrame:
    for k, v in where.items():
        df = df[df[k].isin(v if isinstance(v, (list, tuple)) else [v])]
    return df


def reduce(df: pd.DataFrame, t: Target):
    df = _select(df, t.where)
    if df.empty:
        return np.nan
    df = df[df["year"] > df["year"].max() - t.last_years]
    per_taxon = obs.aggregate(df, by=("member", "taxon", "year"))
    if t.quantity == "dominant":
        ba = per_taxon.groupby("taxon")["ba_m2ha"].mean()
        return ba.idxmax() if ba.max() > 0 else "none"
    if t.quantity in ("h_max_m",):
        return float(per_taxon.groupby(["member", "year"])[t.quantity].max().mean())
    tot = per_taxon.groupby(["member", "year"])[t.quantity].sum()
    return float(tot.mean())


def score_target(value, t: Target) -> dict:
    if t.quantity == "dominant":
        ok = value in t.allowed
        return {"value": value, "in_range": ok, "huber": 1 if ok else 0, "closeness": float(ok)}
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return {"value": value, "in_range": False, "huber": -10, "closeness": 0.0}
    lo, hi = t.lo, (np.inf if t.hi is None else t.hi)
    width = lo if t.hi is None else hi - lo
    ok = lo <= value <= hi
    dist = max(lo - value, value - hi, 0.0)
    far = dist > width
    return {
        "value": value,
        "in_range": ok,
        "huber": 1 if ok else (-10 if far else 0),
        "closeness": float(np.exp(-dist / width)) if value > 0 else 0.0,
    }


def score(df: pd.DataFrame, targets: list[Target]) -> tuple[pd.DataFrame, dict]:
    df = obs.validate(df)
    rows = []
    for t in targets:
        r = score_target(reduce(df, t), t)
        rows.append({"target": t.name, "quantity": t.quantity, "lo": t.lo, "hi": t.hi, **r, "src": t.src})
    res = pd.DataFrame(rows)
    summary = {
        "score": int(res["in_range"].sum()) if len(res) else 0,
        "huber": int(res["huber"].sum()) if len(res) else 0,
        "closeness": float(res["closeness"].sum()) if len(res) else 0.0,
        "n_targets": len(targets),
    }
    return res, summary
