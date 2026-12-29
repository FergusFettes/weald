import runpy
from pathlib import Path

import numpy as np
import pandas as pd

module = runpy.run_path(str(Path(__file__).parents[1] / "experiments" / "weather_order.py"))


def test_weather_preserves_month_pairs_and_years():
    ordered, years, months, mean = module["weather"](1, 50).transpose(1, 0, 2, 3)
    assert sorted(map(tuple, ordered.reshape(50, -1))) == sorted(map(tuple, years.reshape(50, -1)))
    for a, b in zip(ordered.transpose(1, 0, 2), months.transpose(1, 0, 2)):
        assert sorted(map(tuple, a)) == sorted(map(tuple, b))
    assert not np.array_equal(ordered, years)
    assert not np.isin(months[0, :, 0], ordered[ordered[:, 0, 0] == months[0, 0, 0], :, 0]).all()
    np.testing.assert_allclose(mean, np.broadcast_to([0., 1.], mean.shape), atol=1e-14)


def test_species_scores_pool_area_and_average_flows():
    data = pd.DataFrame(dict(
        site="dry", incoming=0, seed=1, arm="ordered", year=[50, 50, 500, 500],
        species=["oak", "beech"] * 2, ba=[2., 0., 1., 1.], stems=10.,
        occupied=[1., 0., .5, 1.], continuous=[1., 0., .5, 0.],
        recruits=[4., 0., 2., 2.], growth=[1., 0., .5, .5],
    ))
    total, kinds = module["scores"](data)
    row = total.iloc[0]
    assert row.effective == 2 and row.late == 50
    assert row.rare == 1.5 and row.unbroken == .5
    assert row.growth == 1 and row.recruits == 4
    assert kinds.loc[("dry", 0, 1, "ordered", "oak"), "recruits"] == 3
