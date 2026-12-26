"""Shared pieces for the benchmark suites: result rows, timers, runner helpers and the designed
synthetic sites."""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np

from ..ground.synthetic import SyntheticGround
from ..run import recipe as R
from ..run.runner import make
from ..taxa.library import load as load_taxa

KINDS = ("invariant", "convergence", "agreement")


@dataclass
class Result:
    kind: str
    suite: str
    case: str
    metric: str
    value: float | str | None
    target: float | str | None = None
    tol: float | None = None
    passed: bool | None = None  # None for measured agreement
    spread: float | None = None  # seed-to-seed sd
    n: int | None = None
    runtime_s: float | None = None
    a: float | None = None  # agreement: mean of the reference arm
    b: float | None = None  # agreement: mean of the compared arm
    status: str = "ran"  # ran | failed | not built
    note: str = ""

    def row(self):
        d = self.__dict__.copy()
        for k in ("value", "target"):
            if d[k] is not None and not isinstance(d[k], str):
                d[k] = float(d[k])
        return d


@dataclass
class Collector:
    results: list = field(default_factory=list)
    min_stems: float = np.inf
    gradients: dict = field(default_factory=dict)
    prior_ranking: object = None

    def add(self, *rs):
        self.results += list(rs)

    def watch(self, raw):
        self.min_stems = min(self.min_stems, float(np.min(raw[..., 0])))


@contextmanager
def timer():
    t = {"s": 0.0}
    t0 = time.perf_counter()
    yield t
    t["s"] = time.perf_counter() - t0


def recipe(rep="bins", **kw):
    rec = R.load("forclim-like")
    rec["representation"] = rep
    rec.update(kw)
    return rec


# Named rule sets. WEALD_PRESET=<name> applies one under every bench runner; explicit arguments still win.
# The default is candidate-2: candidate-1 (ForClim's diameter increment with Huber's light allometry, Bugmann 1994's foliage
# (eqs. 3.18-3.21) and light response by kLa (eqs. 3.22-3.24); bins are diameter classes with face flux) with ForClim
# 1994 establishment limited by seed.
PRESETS = {
    "candidate-1": dict(growth_state="diameter", allometry="light", canopy="forclim1994", light_curve="forclim1994",
                        establishment="weald", gdd_scale="forclim"),
    # the default before candidate-1: height growth, a_adult crowns with LAI_CROWN and k from cast, height classes
    "weald-height": dict(growth_state="height", canopy="weald", light_curve="weald", establishment="weald",
                         gdd_scale="forclim"),
    # the default since weald-candidate-2: ForClim 1994 entry (kLy floor-light gate, per-taxon patch limit) times
    # weald's seed saturation
    "candidate-2": dict(establishment="forclim1994_seeded", gdd_scale="forclim"),
    # ForClim 1994's degree-day sum with Huber 2019's revised kDDMin, the alternative to Bugmann's own limits
    "dd-huber": dict(gdd_scale="forclim1994_sum"),
    "face-flux": dict(bin_flux="face"),  # bins' transfer traced from each class's upper face
    # huber2019projections ch. 3 option E3: one sapling total per stand (kTrMax) shared among the taxa that pass
    "candidate-5": dict(establishment="huber2019_shared", sapling_dbh_sd=0.1),
    "candidate-5-seeded": dict(establishment="huber2019_seeded", sapling_dbh_sd=0.1),
    # candidate-5 with light outside the root, Bugmann's nitrogen at wold's middle supply (its middles run 60-120;
    # low and high a factor of 3 apart), and cohorts in place of bins
    **{f"joint{s}": dict(establishment="huber2019_shared", sapling_dbh_sd=0.1, combine="geometric_light_outside",
                         fertility="forclim1994", n_avail=n, cohort_sizes=20, slots=256)
       for s, n in (("", 90.0), ("-low", 52.0), ("-high", 156.0))},
    # candidate-5 as cohorts (32 slots: palimpsest's Lakes test), alone and with Huber's Table S1 growth groups,
    # with and without his kHMax1 heights
    **{name: dict(establishment="huber2019_shared", sapling_dbh_sd=0.1, cohort_sizes=20, slots=32, **kw)
       for name, kw in (("candidate-5-cohorts", {}), ("candidate-6-groups", dict(kg_rule="g1_listed")),
                        ("candidate-6", dict(kg_rule="g1_listed", h_max_set="huber2019")))},
    # ForClim 1994 eq. 3.28: light times the cube root of the other growth factors
    "candidate-4": dict(combine="geometric_light_outside"),
    "size-mortality": dict(mortality_size=True),  # the default since 24 Dec
    "age-mortality": dict(mortality_size=False),  # ForClim background ln(100) / max_age, the default until 24 Dec
    "graded-drought": dict(drought_form="graded"),  # drought gate as a Hill curve with a tail
    "graded-growth": dict(drought_form="graded_growth"),
    # Step-3 families, each with its own partners; on bins all three run on 10 mean classes so only the rules differ.
    # ForClim 1994 as weald has it: per-taxon entry with seed never limiting, age background mortality, light outside the
    # cube root (eq. 3.28). Not in weald: Bugmann's own kG and his per-species height curve (Huber's g1 and kSMin stand in).
    "family-forclim1994": dict(establishment="forclim1994", mortality_size=False, combine="geometric_light_outside",
                               allometry="taxon"),
    # Huber 2019 as far as weald has it: option E3 entry with sapling spread, his growth groups and kHMax1 heights,
    # size background mortality, his revised kDDMin. Canopy stays ForClim's: his Table S4 crown projection is not
    # confirmed as his main runs' choice.
    "family-huber2019": dict(establishment="huber2019_shared", sapling_dbh_sd=0.1, kg_rule="g1_listed",
                             h_max_set="huber2019", mortality_size=True, gdd_scale="forclim1994_sum"),
    "family-today": {},
    # Huber 2019 with L2, the Pretzsch crown-projection light his best old-growth versions pair with M1 (ch. 3 pp. 148-149)
    "family-huber2019-l2": dict(establishment="huber2019_shared", sapling_dbh_sd=0.1, kg_rule="g1_listed",
                                h_max_set="huber2019", mortality_size=True, gdd_scale="forclim1994_sum", canopy="pretzsch_l2"),
    # Huber 2019's family with weald's entry (ForClim 1994's per-taxon entry times seed saturation) in place of E3
    "family-huber2019-weald-entry": dict(establishment="forclim1994_seeded", sapling_dbh_sd=0.1, kg_rule="g1_listed",
                                         h_max_set="huber2019", mortality_size=True, gdd_scale="forclim1994_sum"),  # the Hill curve on growth only; establishment keeps the gate
    "graded-est": dict(drought_form="graded_est"),  # the Hill curve on establishment only; growth keeps ForClim's
    "top-height": dict(height_growth="top_height"),  # height from yield-table top height at R; hazel seed lag 3
    "top-height-nolag": dict(height_growth="top_height", hazel_seed_lag=0.0),
    "size-plus-age": dict(mortality_form="size_plus_age"),  # Huber size term plus ForClim age hazard
    "size-at-age": dict(mortality_form="size_at_age"),  # size term on the open-grown diameter at max_age
}
AS_INDIVIDUALS = ("joint", "joint-low", "joint-high", "candidate-5-cohorts", "candidate-6-groups", "candidate-6")
BINS_EXTRA = {"candidate-1": dict(bin_axis="dbh", bin_flux="face"),
              "weald-height": dict(bin_axis="height", bin_flux="centre"),
              **{f: dict(n_bins=10, bin_move="mean") for f in ("family-forclim1994", "family-huber2019", "family-today", "family-huber2019-weald-entry", "family-huber2019-l2")}}


def preset(rep, name=None):
    name = name or os.environ.get("WEALD_PRESET", "")
    if name and name not in PRESETS:
        raise KeyError(f"no preset {name}")
    p = dict(PRESETS.get(name, {}))
    return p | BINS_EXTRA.get(name, {}) if rep == "bins" else p


def runner(rep, ground, lib=None, rec_kw=None, **cfg):
    drop = [t for t in os.environ.get("WEALD_DROP", "").split(",") if t]  # bench without these taxa
    if drop:
        lib = lib or load_taxa("british15")
        lib = lib.subset([n for n in lib.names if n not in drop])
    if rep == "bins" and os.environ.get("WEALD_PRESET", "") in AS_INDIVIDUALS:
        rep = "individuals"
        cfg = {k: v for k, v in cfg.items() if k not in ("n_bins", "number", "bin_flux", "bin_axis", "bin_order")}
    return make(recipe(rep, **(rec_kw or {})), ground, lib=lib, **(preset(rep) | cfg))


def boxes_runner(ground, lib=None, **kw):
    """A runner on the 'boxes' preset (weald.run.boxes): ends, drought_slopes and changes as boxes() takes them. Prints its name."""
    from weald.run.boxes import REP, boxes
    cfg, name = boxes(**kw)
    print(name, flush=True)
    return make(recipe(REP), ground, lib=lib, **cfg)


# ForClim: "seeds of all species are always available" (huber2019projections ch. 3 p. 131, p. 177); weald's seed
# term saturates at infinite rain, so establishment rests on est_max and the filters alone.
SEED_RAIN = float("inf")

# Designed sites. Five probe sites span the gradient for one-axis and representation comparisons.
PROBES = {
    "cold": {"t_mean": 3.5, "precip": 900},
    "dry": {"t_mean": 11.0, "precip": 300},
    "mesic": {"t_mean": 9.0, "precip": 850},
    "warm": {"t_mean": 12.0, "precip": 1100},
    "wet": {"t_mean": 9.0, "precip": 900, "wetness": 0.9},
}


def gradient_sites(quick=False):
    temps = [3.0, 5.5, 8.0, 10.5, 13.0] if not quick else [4.0, 10.0]
    precs = [250, 400, 600, 850, 1200] if not quick else [400, 1000]
    depths = [0.3, 1.2] if not quick else [1.2]
    sites = [
        {"t_mean": t, "precip": p, "soil_depth": d} for d in depths for t in temps for p in precs
    ]
    sites += british_sites(quick)
    return sites, {"t_mean": temps, "precip": precs, "soil_depth": depths}


def british_sites(quick=False):
    """Lowland Britain: 550-700 mm, 8-11 C, thin to 1 m soil."""
    temps = [8.0, 9.5, 11.0] if not quick else [9.5]
    precs = [550, 600, 700] if not quick else [600]
    depths = [0.3, 0.5, 1.0] if not quick else [0.3, 1.0]
    return [{"t_mean": t, "precip": p, "soil_depth": d, "set": "british"} for d in depths for t in temps for p in precs]


def probe_ground(patches, names=None, **kw):
    names = names or list(PROBES)
    return SyntheticGround.sites([PROBES[n] for n in names], patches=patches, **kw), names


def taxa(names=None):
    lib = load_taxa("british15")
    return lib.subset(names) if names else lib
