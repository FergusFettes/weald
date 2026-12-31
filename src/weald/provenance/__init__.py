"""Provenance of everything weald runs, joined to the live code.

The walk is wold's (walk.py, copied whole): every function, number and module table of MODULES needs a record in
records.yaml, and `weald provenance` writes the walker's tables to paper/tables. Beside it, the recipe tables of one
recipe: the registered rules it runs, the module constants and the taxon traits it reads (paper/tables/forclim-like)."""

from __future__ import annotations

import ast
import importlib
import importlib.util
from importlib import resources
from pathlib import Path

import pandas as pd
import yaml

from ..core import model as model_mod
from ..ground import synthetic
from ..processes import rates, water
from ..processes.registry import REGISTRY
from .walk import PLAIN, READ, Book

HERE = Path(__file__).parent
STATUSES = ("measured", "published", "adapted", "fitted", "assumed", "borrowed")
MODULES = ("processes.rates", "processes.water", "processes.ground_layer", "core.model", "core.spatial", "ground.synthetic",
           "ground.tiles", "ground.landsim", "ground.contract", "ground.parts", "ground.patched", "run.runner", "run.national",
           "run.events", "run.recipe")
NO_RULES = {  # modules not walked, and why
    "core.rng": "keyed random draws", "processes.browse": "wights' browse rule copied whole; its sources are wights' (docs/deer-and-trees.md there) and its cases in tests/data", "core.reads": "traces which traits a run reads", "processes.registry": "names the rules",
    "observe.table": "lays out the observation table", "taxa.library": "loads the trait tables, whose values carry their own sources",
    "run.null": "a model that does nothing, for checks of the runner", "run.boxes": "names a set of Config choices (orch's rulings for boxes); each number is a Config field's, recorded there", "bench": "scores runs against checks", "cards": "keeps scores",
    "cli": "hands on what it is told", "provenance": "this", "provenance.walk": "this",
}
SHORT = {m.rsplit(".", 1)[-1]: m for m in MODULES}  # "rates.H0" is processes.rates.H0
# Classes whose numeric defaults are numbers of the model, by the name their fields go by in records.yaml.
FIELDS = {"config": ("core.model", "Config"), "synthetic_ground": ("ground.synthetic", "SyntheticGround"),
          "tile_ground": ("ground.tiles", "TileGround"), "landsim_ground": ("ground.landsim", "LandsimGround")}
# Names, indices and copies of recorded numbers.
NOT_RULES = {
    "core.model": {"P_MORT", "P_GROW", "P_RECRUIT", "P_DIST", "P_TRANSFER", "P_EDIT", "P_PLACE", "P_FIRE", "P_STORM", "P_GROUND",
                   "P_EST_EVENT", "P_SAPLING_DBH", "P_SPREAD", "P_SPROUT", "P_VIGOUR", "P_LUMP", "P_GAIN", "P_TOLERANT", "RIDE", "SLOW_CLASSES", "RAW", "CAUSES", "CAUSE_OF", "GAP_H", "GAP_LIGHT"},
    "processes.rates": {"CANOPIES", "DISEASES", "STRESS_AS", "OPTIONAL_TRAITS", "FIRE_TRAITS", "FIRE_CURVES", "WARM_TRAITS", "B94_TRAITS", "CANOPY_TRAITS",
                        "BOUND_TRAITS", "KG_RULES", "ALLOMETRIES", "DBH_GROWTH", "DISTURBANCES", "COMBINE_SRC"},
    "processes.water": {"MELT_RULES", "DRAW_RULES"},
    "processes.ground_layer": {"FIELDS", "MONTHLY", "SCALAR", "STATE", "DATA", "OPTIONAL"},
    "ground.tiles": {"FORMAT", "WETNESS", "CLASS_KEYS"},
    "ground.contract": {"CLASS_FIELDS", "OPTIONAL_CLASS_FIELDS", "SITE_CLASSES", "SUPPLIED_FIELDS", "TRACKED_FIELDS"},
    "ground.parts": {"AREAS"},
    "ground.landsim": {"NY", "NX", "SEA"},
    "run.runner": {"CELL_FIELDS", "CLASS_FIELDS", "GEOMETRY", "SLOT_FIELDS"},
    "run.national": {"PAD", "BY_SPECIES"},
    "run.events": {"LETTERS"},
    "run.recipe": {"BUILT"},
}  # fmt: skip


def _literal(v):
    """The number a default is written as, or None for anything else (a copy of a named constant, a string)."""
    if isinstance(v, ast.UnaryOp) and isinstance(v.op, ast.USub):
        n = _literal(v.operand)
        return None if n is None else -n
    return v.value if isinstance(v, ast.Constant) and type(v.value) in (int, float) else None


def _class_numbers(module: str, name: str | None = None) -> dict[str, dict]:
    """Numeric literal defaults outside PLAIN of each class in a module (or the one named), by class."""
    out = {}
    for c in ast.parse(Path(importlib.util.find_spec(f"weald.{module}").origin).read_text()).body:
        if isinstance(c, ast.ClassDef) and name in (None, c.name):
            nums = {n.target.id: _literal(n.value) for n in c.body if isinstance(n, ast.AnnAssign) and n.value is not None}
            nums = {k: v for k, v in nums.items() if v is not None and v not in PLAIN}
            if nums:
                out[c.name] = nums
    return out


def _source(r: dict) -> str:
    text = "; ".join(x for x in (r.get("cite", ""), r.get("how", r.get("why", ""))) if x)
    return f"assumed: {text}" if r.get("status") == "assumed" else text


def _given() -> dict[str, dict[str, tuple]]:
    """The constants records name, each with its live value: module constants and class defaults."""
    rec, out = yaml.safe_load((HERE / "records.yaml").read_text())["constants"], {}
    for name, r in rec.items():
        if name == "default_read":
            continue
        short, attr = name.split(".", 1)
        if short in FIELDS:
            table = ".".join(FIELDS[short])
            value = _class_numbers(*FIELDS[short])[FIELDS[short][1]][attr]
        else:
            table = SHORT[short]
            value = getattr(importlib.import_module(f"weald.{table}"), attr)
        out.setdefault(table, {})[name] = value, _source(r)
    return out


def _not_rules() -> dict[str, set[str]]:
    out = {m: set(v) for m, v in NOT_RULES.items()}
    for name in yaml.safe_load((HERE / "records.yaml").read_text())["constants"]:
        short, _, attr = name.partition(".")
        if short in SHORT:
            out.setdefault(SHORT[short], set()).add(attr)
    return out


BOOK = Book("weald", MODULES, HERE / "records.yaml", not_rules=_not_rules(), given=_given(), statuses=STATUSES, guess="assumed")
functions, module_tables, constants, write = BOOK.functions, BOOK.module_tables, BOOK.constants, BOOK.write


def records() -> dict:
    return BOOK.records()


def missing() -> dict[str, list[str]]:
    """What the walk finds without a record, and what it cannot see: class defaults, and how a source was read."""
    rec = records()
    parts = [(p, k, r) for p in ("rules", "tables", "constants") for k, r in rec[p].items() if k != "default_read"]
    fields = {f"{short}.{k}" for short, (m, c) in FIELDS.items() for k in _class_numbers(m, c).get(c, {})}
    classes = {f"{m}.{c}" for m in MODULES for c in _class_numbers(m)} - {".".join(v) for v in FIELDS.values()}
    return BOOK.missing() | {
        "class defaults with no record": sorted(fields - set(rec["constants"])),
        "classes with numbers, not in FIELDS": sorted(classes),
        "read, and no source to read": sorted(k for _, k, r in parts if r.get("read", "none") != "none" and not r.get("cite")),
        "cited, and not said how it was read": sorted(k for p, k, r in parts if p != "tables" and r.get("cite") and "read" not in r),
        "read not in READ": sorted(k for _, k, r in parts if r.get("read", "none") not in READ),
    }


# ---- recipe tables ---------------------------------------------------------------------------------------------------

RECIPE_MODULES = {"rates": rates, "water": water, "synthetic": synthetic}
COMPONENTS = (
    "rates.f_gdd", "rates.f_drought", "rates.establishment_gates", "rates.f_wet", "rates.f_base",
    "rates.light_response", "rates.combine", "rates.allometry", "rates.crown_area", "rates.logistic_height",
    "water.two_layer", "water.soil_water_index", "water.top_fraction",
    "spatial.two_dt", "spatial.exponential", "spatial.gaussian", "ground.pet",
)
CONFIG_CONSTANTS = ("disturbance_interval",)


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
    for name, mod in RECIPE_MODULES.items():
        for k, v in vars(mod).items():
            if k.isupper() and isinstance(v, (int, float)) and not isinstance(v, bool):
                out[f"{name}.{k}"] = v
    cfg = cfg or model_mod.Config()
    out |= {f"config.{k}": getattr(cfg, k) for k in CONFIG_CONSTANTS}
    return out


def registered() -> list[str]:
    return [f"{s}/{n}" for s, d in REGISTRY.items() for n in d]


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
    rules += [_row("component", k, rec["rules"][k]) for k in COMPONENTS]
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


def write_recipe(out: Path, recipe: str = "forclim-like") -> pd.DataFrame:
    """The recipe tables of one recipe into out/<recipe>; returns the count by status."""
    from ..run import recipe as R
    from ..taxa.library import load

    rec = R.load(recipe)
    tabs = tables(rec, load(rec.get("taxa", "british15")))
    out = Path(out) / recipe
    out.mkdir(parents=True, exist_ok=True)
    for k, df in tabs.items():
        df.to_csv(out / f"{k}.csv", index=k == "count")
    (out / "provenance.md").write_text(markdown(tabs, recipe))
    return tabs["count"]
