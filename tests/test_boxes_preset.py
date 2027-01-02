import numpy as np
import pytest

from weald.core.model import Config
from weald.run.boxes import ENDS, HASH, YOUNG_MAIN, boxes
from weald.run.runner import Runner, bog_is_very_poor


def test_every_end_must_be_named():
    with pytest.raises(ValueError):
        boxes(young_end="low", seedling_end="hill", drought_slopes="thornthwaite")
    cfg, name = boxes(young_end="low", seedling_end="hill", bog="thin", drought_slopes="thornthwaite")
    assert cfg["wet_slope_guess"] == 0.3 and HASH in name


def test_the_main_young_end_is_named_and_never_a_default():
    assert YOUNG_MAIN == "middle" and YOUNG_MAIN in ENDS["young_end"]
    with pytest.raises(ValueError, match="young_end"):
        boxes(seedling_end="hill", bog="thin", drought_slopes="sun")


def test_the_higher_wet_growth_is_for_bog_alone():
    ends = dict(young_end="middle", seedling_end="hill", drought_slopes="sun")
    cfg, _ = boxes(**ends, bog="thin")
    assert (cfg["wet_slope_guess"], cfg["wet_slope_guess_fed"]) == (0.3, 0.1)
    before, name = boxes(**ends, bog="thin", changes={"wet_slope_guess_fed": 0.3})
    assert before["wet_slope_guess_fed"] == 0.3 and "wet_slope_guess_fed" in name
    assert "wet_slope_guess_fed" not in boxes(**ends, bog="none")[0]


def test_changes_only_to_what_the_preset_holds():
    with pytest.raises(ValueError):
        boxes(young_end="low", seedling_end="hill", bog="none", drought_slopes="thornthwaite", changes={"vigour_keep": 0.9})
    with pytest.raises(ValueError):
        boxes(young_end="low", seedling_end="hill", bog="none", drought_slopes="thornthwaite", vigour_keep=0.9)
    cfg, name = boxes(young_end="high", seedling_end="lowland", bog="none", drought_slopes="thornthwaite", changes={"crown_elm": "own"})
    assert cfg["crown_elm"] == "own" and "changes" in name and "wet_slope" not in cfg
    peat_cfg, peat_name = boxes(young_end="low", seedling_end="hill", bog="thin", drought_slopes="thornthwaite", changes={"poor_peat_entry": (("birch", 1.0),)})
    assert peat_cfg["poor_peat_entry"] == (("birch", 1.0),) and HASH in peat_name


def test_boxes_poor_peat_entry_restores_birch_on_peat_without_moving_pine():
    import numpy as np

    from weald.bench.common import boxes_runner, taxa

    def _peat_ground(base):
        from weald.ground.synthetic import SyntheticGround
        g = SyntheticGround.sites([{"t_mean": 7.0, "precip": 1800.0}], patches=2, cell_m=100.0)

        def forcing(years, read=g.forcing):
            f = dict(read(years))
            sh = np.shape(f["t_cold"]) + (len(g.classes),)
            f |= {"gust": np.full(sh, 10.0), "gust_50": np.full(sh, 41.5), "dams": np.full(sh[:-1], 16.0),
                  "gyc_share": np.full(sh[:-1], 0.8), "water_depth": np.full(sh + (12,), 0.17),
                  "base_status": np.full(sh, base)}
            return f
        return type("G", (), {"pet_form": g.pet_form, "grid": g.grid, "classes": g.classes, "static": g.static,
                              "forcing": staticmethod(forcing), "accept": staticmethod(lambda *a: None)})()

    lib = taxa(["pine", "birch", "alder", "hazel"])
    def _est(base, changes=None):
        import jax.numpy as jnp
        g = _peat_ground(base)
        r = boxes_runner(g, lib=lib, young_end="low", seedling_end="hill", bog="thin",
                         drought_slopes=g.pet_form, changes=changes, light_even=True)
        st = r.init_state(0)
        f = {k: jnp.asarray(v)[0] for k, v in g.forcing(range(1)).items()}
        _, _, _, _, _, drv, *_ = r.model._rates(st, f, r.model.live(r.params))
        return np.asarray(drv["est_ok"][0, 0, 1])

    peat_half = _est(0.1)
    peat_full = _est(0.1, {"poor_peat_entry": (("birch", 1.0),)})
    mineral = _est(0.5)
    np.testing.assert_allclose(peat_half[0], peat_full[0])  # pine unchanged
    np.testing.assert_allclose(peat_half[1] * 2.0, peat_full[1])  # birch doubled back to mineral
    np.testing.assert_allclose(peat_full[:2], mineral[:2])  # pine and birch match mineral once birch unhalved
    assert peat_half[2] == 0.0 and peat_full[2] == 0.0  # alder still barred on peat


NATIVES = ["pine", "birch", "rowan", "aspen", "willow", "alder", "oak", "hazel", "juniper", "holly", "ash", "elm"]


def _ground(water=True, pet_form=None):
    import numpy as np
    from weald.ground.synthetic import SyntheticGround
    g = SyntheticGround.sites([{"t_mean": 7.0, "precip": 1800.0}], patches=2, cell_m=100.0)

    def forcing(years, read=g.forcing):
        f = dict(read(years))
        sh = np.shape(f["t_cold"]) + (len(g.classes),)
        f |= {"gust": np.full(sh, 30.0), "gust_50": np.full(sh, 41.5), "dams": np.full(sh[:-1], 16.0), "gyc_share": np.full(sh[:-1], 0.8)}
        return f | ({"water_depth": np.full(sh + (12,), 1.0)} if water else {})
    return type("G", (), {"pet_form": pet_form or g.pet_form, "grid": g.grid, "classes": g.classes, "static": g.static,
                          "forcing": staticmethod(forcing), "accept": staticmethod(lambda *a: None)})()


@pytest.mark.parametrize("bog", ["none", "thin"])
def test_preset_runs_on_a_box_ground(bog):
    from weald.bench.common import boxes_runner, taxa
    g = _ground()
    r = boxes_runner(g, lib=taxa(NATIVES), young_end="low", seedling_end="hill", bog=bog, drought_slopes=g.pet_form, light_even=True, seed_rain=50.0)
    r.run(range(3), seed=1)


def test_preset_runs_on_sun_ground_and_refuses_crossed_names():
    from weald.bench.common import boxes_runner, taxa
    g = _ground()
    sun_g = _ground(pet_form="sun")
    r = boxes_runner(sun_g, lib=taxa(NATIVES), young_end="low", seedling_end="hill", bog="thin", drought_slopes="sun", light_even=True, seed_rain=50.0)
    r.run(range(2), seed=1)
    with pytest.raises(ValueError, match="never crossed"):
        boxes_runner(sun_g, lib=taxa(NATIVES), young_end="low", seedling_end="hill", bog="thin", drought_slopes="runs", light_even=True)
    with pytest.raises(ValueError, match="never crossed"):
        boxes_runner(g, lib=taxa(NATIVES), young_end="low", seedling_end="hill", bog="thin", drought_slopes="sun", light_even=True)


def test_thin_bog_needs_water_depth():
    from weald.bench.common import boxes_runner, taxa
    g = _ground(water=False)
    r = boxes_runner(g, lib=taxa(NATIVES), young_end="low", seedling_end="hill", bog="thin", drought_slopes=g.pet_form, light_even=True)
    with pytest.raises(ValueError):
        r.run(range(1), seed=1)


def test_winter_gale_spares_birch_with_same_anchorage_and_pine_losses():
    import numpy as np

    from weald.bench.common import boxes_runner, taxa

    g = _ground()
    losses = {}
    for rule in ("gales", "gales_winter", "gales_pulse", "gales_pulse_winter"):
        r = boxes_runner(g, lib=taxa(NATIVES), young_end="low", seedling_end="hill", bog="thin",
                         drought_slopes=g.pet_form, changes={"storm_rule": rule}, light_even=True)
        st = r.init_state(0)
        for k in ("pine", "birch"):
            st, _ = r.plant(st, k, 20 * (np.asarray(st["frac"]) > 0), 15.0, seed=1, year=0)
        losses[rule] = np.stack([np.asarray(r.blow(st, gust, seed=1)[1]).sum(axis=(0, 1, 2))
                                 for gust in range(30, 91, 10)])
        if rule == "gales":
            anchor = r.params["creg"]
        else:
            np.testing.assert_array_equal(r.params["creg"], anchor)
    pine, birch = (r.lib.names.index(k) for k in ("pine", "birch"))
    np.testing.assert_array_equal(losses["gales"][:, pine], losses["gales_winter"][:, pine])
    assert losses["gales"][:, birch].sum() > losses["gales_winter"][:, birch].sum()
    np.testing.assert_array_equal(losses["gales_pulse"][:, pine], losses["gales_pulse_winter"][:, pine])
    assert losses["gales_pulse"][:, birch].sum() > losses["gales_pulse_winter"][:, birch].sum()


def test_interior_gust_reaches_box_stems():
    import numpy as np

    from weald.bench.common import boxes_runner, taxa

    g = _ground()
    losses = {}
    for rule in ("gales", "gales_interior", "gales_pulse"):
        r = boxes_runner(g, lib=taxa(NATIVES), young_end="low", seedling_end="hill", bog="thin",
                         drought_slopes=g.pet_form, changes={"storm_rule": rule}, light_even=True)
        st = r.init_state(0)
        st, _ = r.plant(st, "pine", 80 * (np.asarray(st["frac"]) > 0), 15.0, seed=1, year=0)
        def counts(gust):
            live = np.asarray(st["frac"]) > 0
            return np.stack([np.asarray(r.blow(st, gust, seed=i)[1]).sum(-1)[live] for i in range(1, 13)])

        at_45 = counts(45.0)
        losses[rule] = at_45.sum(axis=1)
        # At the middle of each response curve, identical trees can part company.
        middle = at_45 if rule != "gales" else counts(60.0)
        assert np.count_nonzero((middle > 0) & (middle < 80)) >= 18
        assert (middle / 80).std() > 0.15
    assert np.any(losses["gales_pulse"] != losses["gales_interior"])
    delta = losses["gales_interior"] - losses["gales"]
    assert np.all(delta >= 0) and np.any(delta > 0)


def test_the_middle_is_one_ruler_and_named():
    from weald.processes import rates
    _, low = boxes(young_end="low", seedling_end="hill", bog="none", drought_slopes="sun")
    cfg, name = boxes(young_end="middle", seedling_end="hill", bog="none", drought_slopes="sun")
    assert cfg["young_end"] == "middle" and name == low.replace("young_end=low", "young_end=middle")
    names = list(NATIVES)
    got, ends = rates.young_by_seed(names, "middle"), [rates.young_by_seed(names, e) for e in ("low", "high")]
    assert set(got) == set(names) and round(got["ash"] / got["pine"], 2) == 0.58 and [x["oak"] for x in (ends[0], got, ends[1])] == [0.0016, 0.0046, 0.015]
    outside = {k for k in names if not ends[0][k] <= got[k] <= ends[1][k]}
    assert outside <= {"lime", "juniper", "holly", "yew"}  # the page's guesses, not counts


def test_a_moved_young_number_moves_the_presets_name():
    from weald.run.boxes import YOUNG, fingerprint
    assert fingerprint() == HASH != "c9e2930c"
    assert fingerprint(YOUNG | {"middle": YOUNG["middle"] | {"oak": 0.002}}) != HASH
    assert fingerprint(YOUNG | {"ends": YOUNG["ends"] | {"ash": (0.026, 0.5)}}) != HASH


def test_the_preset_gives_birch_alone_its_measured_leaf():
    from weald.bench.common import boxes_runner, taxa
    from weald.ground.synthetic import SyntheticGround
    from weald.processes import rates
    g, names = SyntheticGround.sites([{}], patches=1), ["pine", "birch", "oak"]
    now, old = (boxes_runner(g, lib=taxa(names), young_end="middle", seedling_end="hill", bog="none", drought_slopes=g.pet_form, light_even=True,
                             changes={"leaf_crown": (), "drought_keep": ()} | c).model for c in ({}, {"leaf_stem": "off"}))
    leaf = [[float(m.params0["fol_c2"][i] * m.params0["fol94_a1"][i] * 20.0 ** m.params0["fol94_a2"][i]) / 2 for i in range(3)] for m in (now, old)]
    a, b, c = rates.LEAF_STEM["birch"]
    assert leaf[0][1] == pytest.approx(c * np.exp(a) * 20.0**b, rel=1e-4) and leaf[1][1] == pytest.approx(34.8, abs=0.1)
    assert leaf[0][::2] == leaf[1][::2]


def test_oak_goes_back_to_its_old_three_by_name():
    from weald.bench.common import boxes_runner, taxa
    from weald.ground.synthetic import SyntheticGround
    from weald.processes.rates import old_oak
    names, was = list(NATIVES), {"low": 0.0012, "middle": 0.002, "high": 0.0028}
    g = SyntheticGround.sites([{}], patches=1, cell_m=30.0)
    for end, old in was.items():
        run = [boxes_runner(g, lib=taxa(names), young_end=end, seedling_end="hill", bog="none", drought_slopes=g.pet_form, light_even=True,
                            changes=c).model._young_m2 for c in ({}, old_oak(end, names))]
        k = names.index("oak")
        assert run[1][k] == old != run[0][k] and (np.delete(run[1], k) == np.delete(run[0], k)).all()
    assert old_oak("low", ["pine"]) == {}


class _Wold:
    """What weald asks of wold's MapGround about bog: one square, a slope with bog on it and a bank."""

    under_bog, at, grown, bog_soil = np.array([True, False]), (np.array([0]), np.array([0])), None, True

    def __init__(self, base, **kw):
        self.slow, self.mapped_bog = {"base_status": np.array([[[base, 0.5]]], "f4")}, np.array([[True, False]])
        self.__dict__ |= kw


class _Wrapped:
    def __init__(self, mg):
        self.mg = mg


def test_bog_over_the_very_poor_mark_is_refused():
    def cfg(**kw):
        return Config(**boxes(young_end="middle", seedling_end="hill", bog="thin", drought_slopes="sun", **kw)[0])
    bog_is_very_poor(cfg(), _Wrapped(_Wold(0.1)))
    with pytest.raises(ValueError, match="1 of 1 mapped bog places"):
        bog_is_very_poor(cfg(), _Wrapped(_Wold(0.125)))
    with pytest.raises(ValueError, match="1 of 1 mapped bog places"):
        bog_is_very_poor(cfg(), _Wold(np.nan))
    with pytest.raises(ValueError, match="does not say"):
        bog_is_very_poor(cfg(), _Wold(0.1, mapped_bog=None))
    with pytest.raises(ValueError, match="grown bog"):
        bog_is_very_poor(cfg(), _Wold(0.1, mapped_bog=None, grown=1, bog_soil=False))
    bog_is_very_poor(cfg(), _Wold(0.1, mapped_bog=None, grown=1))
    bog_is_very_poor(cfg(changes={"wet_slope_guess_fed": 0.3}), _Wold(0.125))  # one growth on all wet ground: nothing to part


def test_the_runner_asks_about_bog_before_it_builds():
    cfg, _ = boxes(young_end="middle", seedling_end="hill", bog="thin", drought_slopes="sun")
    with pytest.raises(ValueError, match="mapped bog places"):
        Runner(Config(**cfg), None, _Wold(0.125, pet_form="sun"))


@pytest.mark.parametrize("bench", ["ash_tolerance", "oak_first"])
def test_an_old_bench_keeps_the_old_oak_unless_its_caller_names_one(bench, monkeypatch):
    import importlib
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "experiments"))
    mod = importlib.import_module(bench)

    def oak(**more):
        if bench == "ash_tolerance":
            r = mod.make(1, 1, **more)
        else:
            monkeypatch.setattr(mod, "M", 1)
            monkeypatch.setitem(mod.ARMS, "trial", more)
            r = mod.make("lowland", "trial", 1)
        return float(r.model._young_m2[list(r.lib.names).index("oak")])
    assert oak() == 0.0028
    assert oak(young_m2=(("oak", 0.0046),)) == 0.0046
    assert oak(young_oak="old_low") == 0.0012


def test_oak_first_old_leaf_flag_and_mix_cell_follow_preset(monkeypatch):
    import ast
    import importlib
    from pathlib import Path

    from weald.run.boxes import BOXES

    root = Path(__file__).parents[1]
    monkeypatch.syspath_prepend(str(root / "experiments"))
    mod = importlib.import_module("oak_first")
    monkeypatch.setattr(mod, "M", 1)
    monkeypatch.setattr(mod, "OLD_LEAF", True)
    monkeypatch.setitem(mod.ARMS, "trial", {})
    assert mod.make("lowland", "trial", 1).model.cfg.leaf_stem == "off"
    monkeypatch.setitem(mod.ARMS, "trial", {"leaf_stem": "forrester2017_birch"})
    assert mod.make("lowland", "trial", 1).model.cfg.leaf_stem == "forrester2017_birch"
    monkeypatch.setattr(mod, "OLD_LEAF", False)
    monkeypatch.setitem(mod.ARMS, "trial", {})
    assert mod.make("lowland", "trial", 1).model.cfg.leaf_stem == BOXES["leaf_stem"]

    # mix_cell.py follows the preset's leaf_stem so closed_deaths.py's base/table/size arms do not mix two leaves.
    tree = ast.parse((root / "bench_box/mix_cell.py").read_text())
    today_calls = [
        node.value for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "TODAY" for t in node.targets)
        and isinstance(node.value, ast.Call)
    ]
    assert len(today_calls) == 1
    leaf_kw = {kw.arg: ast.unparse(kw.value) for kw in today_calls[0].keywords}
    assert leaf_kw.get("leaf_stem") == "BOXES['leaf_stem']"
