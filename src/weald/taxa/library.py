"""Taxon library: traits with value, unit, src and method. Parameters are derived by bindings."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import numpy as np
import yaml


@dataclass
class Library:
    name: str
    taxa: dict  # taxon -> {trait: {value, unit, src, method}}

    @property
    def names(self) -> list[str]:
        return list(self.taxa)

    def subset(self, names: list[str]) -> Library:
        return Library(self.name, {n: self.taxa[n] for n in names})

    def has(self, trait: str) -> list[str]:
        return [n for n, t in self.taxa.items() if trait in t]

    def value(self, trait: str) -> np.ndarray:
        missing = [n for n, t in self.taxa.items() if trait not in t]
        if missing:
            raise KeyError(f"trait {trait!r} missing for {missing}")
        v = [t[trait]["value"] for t in self.taxa.values()]
        return np.array(v) if isinstance(v[0], str) else np.array(v, float)

    def method(self, trait: str) -> dict[str, str]:
        return {n: t[trait]["method"] for n, t in self.taxa.items() if trait in t}

    def arrays(self, traits) -> dict[str, np.ndarray]:
        return {k: self.value(k) for k in traits}

    def optional(self, traits) -> dict[str, np.ndarray]:
        """Traits only some taxa carry: NaN where a taxon has none."""
        return {k: np.array([t[k]["value"] if k in t else np.nan for t in self.taxa.values()], float) for k in traits}


def load(name_or_path: str = "british15") -> Library:
    """A library by name or path; "a+b" merges libraries in order, trait by trait, so a later
    library can add taxa or override some traits of earlier ones."""
    if "+" in name_or_path:
        libs = [load(n) for n in name_or_path.split("+")]
        taxa = {}
        for lib in libs:
            for n, t in lib.taxa.items():
                taxa[n] = taxa.get(n, {}) | t
        return Library(name_or_path, taxa)
    p = Path(name_or_path)
    if not p.exists():
        p = Path(str(resources.files("weald.taxa") / "data" / f"{name_or_path}.yaml"))
    d = yaml.safe_load(p.read_text())
    return Library(d.get("library", p.stem), {n: t["traits"] for n, t in d["taxa"].items()})
