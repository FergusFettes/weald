"""Registry of process implementations. Each declares the traits, fields and tree state it needs,
the representations it supports and its source, so a recipe can be checked before it runs."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

SLOTS = (
    "drivers",
    "light",
    "growth",
    "mortality",
    "seed",
    "dispersal",
    "establishment",
    "disturbance",
    "pests",
)
REPRESENTATIONS = ("bins", "individuals")


@dataclass(frozen=True)
class Impl:
    slot: str
    name: str
    fn: Callable
    traits: tuple[str, ...] = ()
    fields: tuple[str, ...] = ()
    state: tuple[str, ...] = ()
    representations: tuple[str, ...] = REPRESENTATIONS
    src: str = ""
    options: dict = field(default_factory=dict)


REGISTRY: dict[str, dict[str, Impl]] = {s: {} for s in SLOTS}


def register(slot: str, name: str, **kw):
    def deco(fn):
        REGISTRY[slot][name] = Impl(slot, name, fn, **kw)
        return fn

    return deco


def get(slot: str, name: str) -> Impl:
    try:
        return REGISTRY[slot][name]
    except KeyError:
        raise KeyError(f"no {slot} implementation {name!r}; have {sorted(REGISTRY[slot])}") from None
