import pytest

from weald.run.boxes import BOXES, HASH, boxes


def test_every_end_must_be_named():
    with pytest.raises(ValueError):
        boxes(young_end="low", seedling_end="hill", drought_slopes="thornthwaite")
    cfg, name = boxes(young_end="low", seedling_end="hill", bog="thin", drought_slopes="thornthwaite")
    assert cfg["wet_slope_guess"] == 0.1 and HASH in name


def test_changes_only_to_what_the_preset_holds():
    with pytest.raises(ValueError):
        boxes(young_end="low", seedling_end="hill", bog="none", drought_slopes="thornthwaite", changes={"vigour_keep": 0.9})
    with pytest.raises(ValueError):
        boxes(young_end="low", seedling_end="hill", bog="none", drought_slopes="thornthwaite", vigour_keep=0.9)
    cfg, name = boxes(young_end="high", seedling_end="lowland", bog="none", drought_slopes="thornthwaite", changes={"crown_elm": "own"})
    assert cfg["crown_elm"] == "own" and "changes" in name and "wet_slope" not in cfg


NATIVES = ["pine", "birch", "rowan", "aspen", "willow", "alder", "oak", "hazel", "juniper", "holly", "ash", "elm"]


def _ground(water=True):
    import numpy as np
    from weald.ground.synthetic import SyntheticGround
    g = SyntheticGround.sites([{"t_mean": 7.0, "precip": 1800.0}], patches=2, cell_m=100.0)

    def forcing(years, read=g.forcing):
        f = dict(read(years))
        sh = np.shape(f["t_cold"]) + (len(g.classes),)
        f |= {"gust": np.full(sh, 30.0), "gust_50": np.full(sh, 41.5), "dams": np.full(sh[:-1], 16.0), "gyc_share": np.full(sh[:-1], 0.8)}
        return f | ({"water_depth": np.full(sh + (12,), 1.0)} if water else {})
    return type("G", (), {"pet_form": g.pet_form, "grid": g.grid, "classes": g.classes, "static": g.static,
                          "forcing": staticmethod(forcing), "accept": staticmethod(lambda *a: None)})()


@pytest.mark.parametrize("bog", ["none", "thin"])
def test_preset_runs_on_a_box_ground(bog):
    from weald.bench.common import boxes_runner, taxa
    g = _ground()
    r = boxes_runner(g, lib=taxa(NATIVES), young_end="low", seedling_end="hill", bog=bog, drought_slopes=g.pet_form, light_even=True, seed_rain=50.0)
    r.run(range(3), seed=1)


def test_thin_bog_needs_water_depth():
    from weald.bench.common import boxes_runner, taxa
    g = _ground(water=False)
    r = boxes_runner(g, lib=taxa(NATIVES), young_end="low", seedling_end="hill", bog="thin", drought_slopes=g.pet_form, light_even=True)
    with pytest.raises(ValueError):
        r.run(range(1), seed=1)
