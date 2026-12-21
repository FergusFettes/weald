"""Recipes: a YAML file naming one implementation per slot, checked against the registry, the taxon
library and the ground before it runs."""

from __future__ import annotations

import re
from dataclasses import replace
from importlib import resources
from pathlib import Path

import yaml

from ..core.model import Config
from ..ground.contract import Ownership
from ..processes import rates
from ..processes.registry import REGISTRY, SLOTS, get
from ..taxa.library import Library

BUILT = {"pests": [], "disturbance": ["patch_reset"]}


class _Loader(yaml.SafeLoader):
    """YAML 1.1 reads on/off/yes/no as booleans, which would turn the `off:` key into False."""


_Loader.yaml_implicit_resolvers = {
    k: [(tag, rx) for tag, rx in v if tag != "tag:yaml.org,2002:bool"]
    for k, v in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
_Loader.add_implicit_resolver("tag:yaml.org,2002:bool", re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"),
                              list("tTfF"))


def load(name_or_path: str) -> dict:
    p = Path(name_or_path)
    if not p.exists():
        p = Path(str(resources.files("weald") / "recipes" / f"{name_or_path}.yaml"))
    return yaml.load(p.read_text(), Loader=_Loader)


def _names(slot_value) -> list[tuple[str, dict]]:
    if slot_value in (None, [], {}):
        return []
    if isinstance(slot_value, str):
        return [(slot_value, {})]
    if isinstance(slot_value, dict):
        if "use" in slot_value:
            return [(slot_value["use"], {k: v for k, v in slot_value.items() if k != "use"})]
        return [(v, {"key": k}) for k, v in slot_value.items()]
    return [x for v in slot_value for x in _names(v)]


def to_config(rec: dict, **overrides) -> Config:
    s = rec.get("slots", {})
    g = rec.get("ground", {})
    own = Ownership(**g)
    growth = _names(s.get("growth"))
    dist = _names(s.get("disturbance"))
    disp = s.get("dispersal", {"local": "none"})
    local = disp.get("local", "none") if isinstance(disp, dict) else disp
    cfg = Config(
        representation=rec.get("representation", "bins"),
        number=rec.get("number", "whole"),
        drivers=_names(s.get("drivers"))[0][0] if s.get("drivers") else "degree_day_soil_water",
        combine=growth[0][1].get("combine", "square_root") if growth else "square_root",
        mortality=tuple(n for n, _ in _names(s.get("mortality"))),
        disturbance_interval=dist[0][1].get("interval_yr") if dist else None,
        dispersal=local,
        soil=own.soil,
        water=own.water,
        off=frozenset(rec.get("off", [])),
        **rec.get("settings", {}),
    )
    return replace(cfg, **overrides)


def check(rec: dict, lib: Library, ground_fields: set[str] | None = None) -> dict:
    """Resolve every slot. Returns {errors, traits, priors}: unresolved (taxon, trait) pairs are
    errors; traits resting on a prior are listed per taxon."""
    errors, traits, fields = [], set(rates.BOUND_TRAITS), set()
    rep = rec.get("representation", "bins")
    for slot in SLOTS:
        for name, _ in _names(rec.get("slots", {}).get(slot)):
            if slot == "dispersal":
                if name not in ("none", "two_dt", "exponential", "gaussian"):
                    errors.append(f"dispersal: unknown kernel {name!r}")
                continue
            if name not in REGISTRY[slot]:
                errors.append(f"{slot}: no implementation {name!r}")
                continue
            impl = get(slot, name)
            if rep not in impl.representations:
                errors.append(f"{slot}.{name} does not support {rep}")
            traits |= set(impl.traits)
            fields |= set(impl.fields)
    own = Ownership(**rec.get("ground", {}))
    fields |= own.required_fields()
    fields.discard("moisture") if own.water == "tracked" else None
    for t in sorted(traits):
        missing = [n for n in lib.names if t not in lib.taxa[n]]
        errors += [f"trait {t!r} missing for {n}" for n in missing]
    if ground_fields is not None:
        errors += [f"ground lacks field {f!r}" for f in sorted(fields - ground_fields)]
    priors = {t: sorted(n for n, m in lib.method(t).items() if m == "prior") for t in sorted(traits)}
    return {"errors": errors, "traits": sorted(traits), "fields": sorted(fields), "priors": priors}
