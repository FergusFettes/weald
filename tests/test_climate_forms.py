"""climate="yearly": limits defined on long-run means read a running mean of the years seen."""

import numpy as np

from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround


def test_running_cold_mean_over_twenty_years():
    g = SyntheticGround.sites([{}], patches=2, t_sd=1.5, seed=3)
    run = runner("bins", g, seed_rain=1.0, climate="yearly")
    f1, f2 = run.forcing(range(0, 15)), run.forcing(range(15, 30))
    tc = np.concatenate([np.asarray(f1["t_cold"]), np.asarray(f2["t_cold"])])
    t20 = np.concatenate([np.asarray(f1["t_cold20"]), np.asarray(f2["t_cold20"])])
    for y in (0, 7, 19, 25, 29):
        assert np.allclose(t20[y], tc[max(0, y - 19):y + 1].mean(0))
    again = np.asarray(run.forcing(range(0, 3))["t_cold20"])  # a fresh run starts afresh
    assert np.allclose(again[0], tc[0])


def test_average_form_is_the_default_and_unchanged():
    g = SyntheticGround.sites([{}], patches=2)
    a = runner("bins", g, seed_rain=1.0).run(range(20), seed=1)[1]
    b = runner("bins", g, seed_rain=1.0, climate="average").run(range(20), seed=1)[1]
    c = runner("bins", g, seed_rain=1.0, climate="yearly").run(range(20), seed=1)[1]
    assert np.array_equal(a, b) and np.array_equal(a, c)  # constant climate: the mean is the year


def test_switches_reach_the_limits():
    g = SyntheticGround.sites([dict(t_mean=7.5)], patches=4, t_sd=1.5, seed=3)
    run = lambda **kw: runner("bins", g, seed_rain=1.0, **kw).run(range(120), seed=1)[1]  # noqa: E731
    avg, yearly, year_seed = run(), run(climate="yearly"), run(climate="yearly", seed_warmth="year")
    assert not np.array_equal(avg, yearly)
    assert not np.array_equal(yearly, year_seed)
