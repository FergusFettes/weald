import pytest

from weald.bench.common import runner
from weald.core.reads import trait_reads
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.taxa.library import load

LIB = load("british15")
G = SyntheticGround.sites([{}])
TRAITS = LIB.arrays(rates.BOUND_TRAITS) | LIB.optional(rates.OPTIONAL_TRAITS)


def test_reads_follow_the_config():
    size = trait_reads(runner("bins", G, lib=LIB), TRAITS, only={"max_age", "d_max", "lc", "kla94", "disp_m"})
    assert size == {"max_age": "unread", "d_max": "read", "lc": "unread", "kla94": "read", "disp_m": "unread"}
    other = trait_reads(runner("bins", G, lib=LIB, mortality_size=False, light_curve="weald", dispersal="two_dt"),
                        TRAITS, only={"max_age", "d_max", "lc", "kla94", "disp_m"})
    assert other == {"max_age": "read", "d_max": "unread", "lc": "read", "kla94": "unread", "disp_m": "built"}


def test_a_change_nothing_reads_is_refused():
    with pytest.raises(ValueError, match="nothing in it reads"):
        runner("bins", G, lib=LIB, lc_rule="niinemets_rank").run(range(1))
    runner("bins", G, lib=LIB, lc_rule="niinemets_rank", light_curve="weald").run(range(1))
    run = runner("bins", G, lib=LIB)
    with pytest.raises(ValueError, match="nothing in this config reads"):
        run.run(range(1), params=run.params | {"lc": run.params["lc"] * 1.1})


def test_storm_and_fire_together_trace_both_events():
    from weald.core.reads import _programs
    n = {d: len(_programs(runner("bins", G, lib=LIB, disturbance=d))[1]) for d in ("none", "storm", "fire", "storm+fire")}
    assert n == {"none": 1, "storm": 2, "fire": 2, "storm+fire": 3}


def test_a_trait_the_config_replaces_counts_as_read():
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.taxa.library import load
    r = runner("bins", SyntheticGround.sites([{"t_mean": 8.5}], patches=2), lib=load("british15").subset(["pine"]),
               h_max_set="huber2019")
    r.run(range(0, 2))
