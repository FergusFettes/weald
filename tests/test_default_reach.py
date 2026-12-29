"""Which taxa each optional trait reaches under the default rules. A new record in the trait table changes this list and
fails here, so a default cannot move unseen: update EXPECTED and write the change down (Switches row)."""
import numpy as np

from weald.core.model import Config
from weald.processes import rates
from weald.taxa.library import load

HAS = {"sat_lim": {"alder", "ash", "birch", "elm", "lime", "oak", "rowan"}, "root_beta": {"juniper", "pine", "yew"},
       "flood_entry_min": {"ash", "birch", "elm", "lime", "oak", "rowan"},
       "sat_growth": {"alder", "ash", "birch", "elm", "lime", "oak", "rowan"}, "sat_lim_repeated": {"alder"},
       "very_poor_esc": {"alder", "ash", "aspen", "beech", "birch", "elm", "hazel", "holly", "juniper", "lime", "oak", "pine", "rowan",
                         "willow", "yew"},
       "poor_peat_entry": {"alder", "birch", "pine"},
       "shade_score": {"alder", "ash", "aspen", "beech", "birch", "elm", "hazel", "holly", "juniper", "lime", "oak", "pine", "rowan",
                       "willow", "yew"},
       "kg_peak_obs": set()}  # Sitka's alone, outside british15
DEFAULT_SAT_LIMIT = {"alder"}  # taxa whose saturation limit under the default wet_days is their own sat_lim


def test_optional_records():
    lib = load("british15")
    o = lib.optional(rates.OPTIONAL_TRAITS)
    assert {k: {n for n, v in zip(lib.names, o[k]) if not np.isnan(v)} for k in rates.OPTIONAL_TRAITS} == HAS


def test_default_wet_rules_reach():
    cfg = Config()
    assert not cfg.flood_entry
    assert cfg.wet_growth == "table"  # sat_growth reaches no default
    lib = load("british15")
    p = rates.bind(lib.arrays(rates.BOUND_TRAITS) | lib.optional(rates.OPTIONAL_TRAITS))
    wd, fd = np.zeros((12,)), np.zeros(())
    own, _ = rates.wet_stress(wd, fd, cfg.wet_depth, p, cfg.wet_ramp, cfg.wet_days)
    score, _ = rates.wet_stress(wd, fd, cfg.wet_depth, p, cfg.wet_ramp, "score")
    assert {n for n, a, b in zip(lib.names, np.asarray(own), np.asarray(score)) if not np.isclose(a, b)} == DEFAULT_SAT_LIMIT
