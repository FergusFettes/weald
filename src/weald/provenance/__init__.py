"""Provenance tables generated from the code: every registered rule, model component, module constant and
taxon trait a recipe runs, joined to its record in records.yaml. Values are read from the live modules."""

from __future__ import annotations

from importlib import resources

import pandas as pd
import yaml

from ..core import model as model_mod
from ..ground import synthetic
from ..processes import rates, water
from ..processes.registry import REGISTRY

STATUSES = ("measured", "published", "adapted", "fitted", "assumed", "borrowed")
MODULES = {"rates": rates, "water": water, "synthetic": synthetic}
COMPONENTS = (
    "rates.f_gdd", "rates.f_drought", "rates.establishment_gates", "rates.f_wet", "rates.f_base",
    "rates.light_response", "rates.combine", "rates.allometry", "rates.crown_area", "rates.logistic_height",
    "water.two_layer", "water.soil_water_index", "water.top_fraction",
    "spatial.two_dt", "spatial.exponential", "spatial.gaussian", "ground.pet",
)
CONFIG_CONSTANTS = ("disturbance_interval",)


def records() -> dict:
    return yaml.safe_load((resources.files("weald.provenance") / "records.yaml").read_text())


def trait_classes() -> dict:
    """taxon -> trait -> {class, note}, for traits the libraries mark sourced."""
    return yaml.safe_load((resources.files("weald.taxa") / "data" / "trait_classes.yaml").read_text())


def _const_row(name, r, value):
    """A constant's row; a value other than the one its record describes is assumed and uncited."""
    rv = r.get("value", value)
    same = (rv is None and value is None) or (rv is not None and value is not None and float(rv) == float(value))
    if same:
        return _row("constant", name, r, value)
    return {"kind": "constant", "name": name, "value": value, "equation": r.get("equation", ""), "status": "assumed",
            "cite": "", "how / why": f"this run uses {value}; the record describes {rv}", "range": r.get("range")}


def module_constants(cfg=None) -> dict[str, float]:
    """Scalar upper-case constants of the rate, water and synthetic-ground modules, and the config values with
    records (cfg's, else the defaults)."""
    out = {}
    for name, mod in MODULES.items():
        for k, v in vars(mod).items():
            if k.isupper() and isinstance(v, (int, float)) and not isinstance(v, bool):
                out[f"{name}.{k}"] = v
    cfg = cfg or model_mod.Config()
    out |= {f"config.{k}": getattr(cfg, k) for k in CONFIG_CONSTANTS}
    return out


def registered() -> list[str]:
    return [f"{s}/{n}" for s, d in REGISTRY.items() for n in d]


def missing() -> dict[str, list[str]]:
    """Everything that runs but has no record, or whose record lacks a valid status."""
    rec = records()
    bad = lambda r: r is None or r.get("status") not in STATUSES  # noqa: E731
    return {
        "rules": [k for k in registered() if bad(rec["rules"].get(k))],
        "components": [k for k in COMPONENTS if bad(rec["components"].get(k))],
        "constants": [k for k in module_constants() if bad(rec["constants"].get(k))],
    }


def _row(kind, name, r, value=None):
    return {"kind": kind, "name": name, "value": value, "equation": r.get("equation", ""),
            "status": r["status"], "cite": r.get("cite", ""), "how / why": r.get("how", r.get("why", "")),
            "range": r.get("range")}


def tables(recipe: dict, lib) -> dict[str, pd.DataFrame]:
    """rules, constants and traits for one recipe, plus a count by status."""
    from ..run.recipe import _names, to_config

    rec = records()
    cfg = to_config(recipe)
    used = {"drivers/" + cfg.drivers, "light/layered_beer_lambert", "growth/optimum_times_reduction",
            "seed/per_crown_area"}
    if cfg.establishment == "weald":
        used.add("establishment/shared_cap_then_filters")
    used |= {f"mortality/{m}" for m in cfg.mortality}
    used |= {f"disturbance/{n}" for n, _ in _names(recipe.get("slots", {}).get("disturbance"))}
    rules = [_row("rule", k, rec["rules"][k]) for k in registered() if k in used]
    if cfg.establishment != "weald":
        k = f"establishment/{cfg.establishment}"
        rules.append(_row("rule", k, rec["rules"][k]))
    rules += [_row("component", k, rec["components"][k]) for k in COMPONENTS]
    consts = [_const_row(k, rec["constants"][k], v) for k, v in module_constants(cfg).items()]
    classes = trait_classes()
    got = traced_reads(cfg, lib)
    read = {t for t, v in got.items() if v != "unread"}
    traits = []
    for t, d in lib.taxa.items():
        for k, v in d.items():
            if k not in read:
                continue
            if v["method"] == "sourced":
                status = classes.get(t, {}).get(k, {}).get("class")
                if status is None:
                    raise KeyError(f"{t}.{k} is sourced but has no class in trait_classes.yaml")
            else:
                status = {"derived": "adapted"}.get(v["method"], "assumed")
            traits.append({"taxon": t, "trait": k, "value": v["value"], "unit": v.get("unit", ""),
                           "status": status, "cite": v.get("src", "")})
    rules, consts, traits = pd.DataFrame(rules), pd.DataFrame(consts), pd.DataFrame(traits)
    count = pd.DataFrame({
        name: df["status"].value_counts().reindex(STATUSES, fill_value=0)
        for name, df in (("rules", rules), ("constants", consts), ("traits", traits))
    }).T
    unread = pd.DataFrame({"trait": sorted(t for t, v in got.items() if v == "unread")})
    return {"rules": rules, "constants": consts, "traits": traits, "count": count, "unread": unread}


def traced_reads(cfg, lib) -> dict[str, str]:
    """trait -> read | built | unread for this config, from the traced step on three small synthetic sites."""
    from ..core.reads import trait_reads
    from ..ground.synthetic import SyntheticGround
    from ..processes import rates
    from ..run.runner import Runner

    g = SyntheticGround.sites([{"t_mean": 9.0, "precip": 800.0}, {"t_mean": 11.0, "precip": 450.0, "soil_depth": 0.3},
                               {"t_mean": 5.0, "precip": 1500.0, "wetness": 0.6}])
    return trait_reads(Runner(cfg, lib, g), lib.arrays(rates.BOUND_TRAITS) | lib.optional(rates.OPTIONAL_TRAITS))


def _md_table(df: pd.DataFrame, cols) -> list[str]:
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df[cols].itertuples(index=False):
        out.append("| " + " | ".join("" if v is None else str(v).replace("|", "/").replace("\n", " ") for v in r) + " |")
    return out


def markdown(tabs: dict, title: str) -> str:
    L = [f"# Provenance: {title}", "", "Generated by `weald provenance` from the code and `provenance/records.yaml`.", ""]
    L += ["## Count by status", ""] + _md_table(tabs["count"].reset_index(names="kind"), ["kind", *STATUSES]) + [""]
    L += ["## Rules and components", ""] + _md_table(tabs["rules"], ["kind", "name", "equation", "status", "cite", "how / why"]) + [""]
    L += ["## Constants", ""] + _md_table(tabs["constants"], ["name", "value", "status", "cite", "how / why", "range"]) + [""]
    L += ["## Taxon traits", ""] + _md_table(tabs["traits"], ["taxon", "trait", "value", "unit", "status", "cite"])
    if "unread" in tabs and len(tabs["unread"]):
        L += ["", "## Traits this recipe does not read", "", ", ".join(tabs["unread"]["trait"])]
    return "\n".join(L) + "\n"
