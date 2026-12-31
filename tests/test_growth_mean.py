import jax.numpy as jnp
import numpy as np
import pytest

from weald.bench.common import runner
from weald.core.model import RAW
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.taxa.library import load

MORT = ("background_max_age", "slow_growth_forclim", "growth_table")


def _r(mean, rep="individuals", **kw):
    g = SyntheticGround.sites([{}, {"t_mean": 9.0}], patches=4)
    extra = dict(slots=256, patch_m2=900.0) if rep == "individuals" else {}
    kw = {"mortality": MORT} | kw
    return runner(rep, g, lib=load("british15").subset(["oak", "birch"]), seed_rain=20.0, growth_mean=mean, **extra, **kw)


def test_one_nil_year_moves_the_tables_growth_a_tenth_once_a_tree_has_ten_years():
    rows = rates.growth_death_rows(["elm"])
    p = {f"gd{i}": jnp.asarray(rows[:, i]) for i in range(6)} | {"mort_bg": jnp.asarray([0.0])}
    dbh = jnp.full(1, 20.0)
    year = rates.growth_table(None, {"dd": jnp.zeros(1), "dbh": dbh}, p)
    mean = rates.growth_table(None, {"dd": jnp.zeros(1), "dd_table": jnp.full(1, 0.36), "dbh": dbh}, p)
    assert float(mean[0]) < 0.5 * float(year[0])


def test_steady_growth_reads_the_same_and_the_count_tops_at_ten():
    r = _r(10)
    st = r.init_state(0)
    st, raw, _ = r.run(range(40), state=st, seed=1)
    n, k = np.asarray(st["n"]), np.asarray(st["dd_n"])
    assert k.max() == 10 and (k[n <= 0] == 0).all() and (k[n > 0] >= 1).mean() > 0.9  # nought: this year's recruits
    a = float(np.asarray(raw)[-1][..., RAW.index("ba")].sum())
    b = float(np.asarray(_r(0).run(range(40), seed=1)[1])[-1][..., RAW.index("ba")].sum())
    assert a == pytest.approx(b, rel=0.05), (a, b)  # synthetic weather is steady; size alone moves growth


def test_a_planted_tree_starts_with_no_growth_to_its_name():
    r = _r(10)
    st = r.init_state(0)
    st, _, _ = r.run(range(15), state=st, seed=1)
    full = np.asarray(st["n"]) > 0
    st2, added = r.plant(st, "oak", np.ones(st["frac"].shape), 1.3, seed=1, year=15)
    new = (np.asarray(st2["n"]) > 0) & ~full
    assert new.any() and (np.asarray(st2["dd_n"])[new] == 0).all() and np.array_equal(np.asarray(st2["dd_n"])[full], np.asarray(st["dd_n"])[full])


@pytest.mark.parametrize("kw", [dict(n_bins=10, bin_move="mean"), dict()])
def test_classes_carry_the_mean_with_their_stems_and_read_the_same_under_steady_growth(kw):
    on, off = _r(10, rep="bins", **kw), _r(0, rep="bins", **kw)
    st, raw, _ = on.run(range(40), seed=1)
    n, k, bar = (np.asarray(st[x], float) for x in ("n", "dd_n", "dd_bar"))
    assert (k[n <= 0] == 0).all() and 0 < k[n > 0].max() <= 10 and (bar[n > 0] > 0).mean() > 0.5
    a = float(np.asarray(raw)[-1][..., RAW.index("ba")].sum())
    b = float(np.asarray(off.run(range(40), seed=1)[1])[-1][..., RAW.index("ba")].sum())
    assert a == pytest.approx(b, rel=0.05), (a, b)
    st2 = on.model.transfer(st | {"frac": jnp.asarray(st["frac"])}, jnp.asarray(st["frac"])[..., ::-1], jnp.zeros(st["frac"].shape[:-1], jnp.uint32), 1, 40)
    assert float(np.asarray(st2["n"]).sum()) == pytest.approx(float(n.sum())) and np.isfinite(np.asarray(st2["dd_bar"])).all()
    kept = lambda x: float((np.asarray(x["n"]) * np.asarray(x["dd_bar"], float)).sum())  # noqa: E731
    assert kept(st2) == pytest.approx(kept(st), rel=1e-5)


def test_the_mean_needs_the_table():
    with pytest.raises(ValueError, match="growth_mean"):
        runner("individuals", SyntheticGround.sites([{}], patches=1), lib=load("british15").subset(["oak"]), growth_mean=10)


def test_founders_sown_by_national_start_with_no_growth_to_their_name():
    from weald.run.national import National
    g = SyntheticGround.sites([{}] * 4, patches=4, cell_m=1000.0)
    r = runner("individuals", g, lib=load("british15").subset(["birch"]), seed_rain=0.0, establishment="counted_seed", est_light="score",
               disturbance_interval=None, dispersal="none", patch_m2=900.0, mortality=MORT, growth_mean=10)
    st = r.init_state(0)
    st = st | {"dd_n": st["dd_n"] + 7.0}
    fm = np.ones((*st["frac"].shape[:2], 1))
    for compiled in (False, True):
        out = National._found(r, st, fm, np.random.default_rng(1), weighted=True, compiled=compiled)
        on = np.asarray(out["n"]) > 0
        assert on.any() and (np.asarray(out["dd_n"])[on] == 0).all()


def test_slow_young_birch_and_pine_counted_others_at_two_ends():
    dd = jnp.asarray([0.02, 0.1, 0.2, 0.5])  # ring 0.1, 0.5, 1, 2.5 mm
    one = lambda who, end: np.asarray(rates.young_slow_p(dd, jnp.full(4, who), end))  # noqa: E731
    assert one(1, "kind") == pytest.approx([0.19, 0.14, 0.065, 0.017]) and np.array_equal(one(1, "kind"), one(1, "hard"))
    assert one(2, "kind") == pytest.approx([0.091, 0.091, 0.091, 0.054])  # 2.5 mm: halfway down to birch's last
    assert one(0, "hard") == pytest.approx(one(1, "hard")) and one(0, "kind")[0] == pytest.approx(0.044)
    assert one(0, "kind")[3] == pytest.approx(0.017 * 0.044 / 0.19)  # held at its own last, no step up


def test_slow_young_shares_the_count_and_runs():
    r = _r(10, mortality=MORT + ("slow_young",), young_slow="kind")
    st, raw, _ = r.run(range(30), state=r.init_state(0), seed=1)
    assert st["dd_n"].dtype == jnp.int8 and st["dd_bar5"].dtype == jnp.float32 and int(np.asarray(st["dd_n"]).max()) == 10
    with pytest.raises(ValueError, match="slow_young"):
        _r(10, young_slow="kind")
    with pytest.raises(ValueError, match="twice"):
        _r(10, mortality=MORT + ("slow_young", "shade_young"), young_slow="kind", young_light="counted")


def test_slow_young_waits_for_five_years_to_a_mean():
    drv = {"young_slow_hz": jnp.full(2, 0.2), "dbh": jnp.full(2, 1.0), "young_slow_on": jnp.asarray([0.0, 1.0])}
    assert np.asarray(rates.slow_young(jnp.ones(2), drv, {})).tolist() == [0.0, 0.2]


def test_slow_mean_reads_the_five_year_mean_for_stems_from_4_cm_and_leaves_the_count_alone():
    on = _r(10, slow_mean=True)
    st, raw, _ = on.run(range(40), seed=1)
    assert "dd_bar5" in st and int(np.asarray(st["dd_n"]).max()) == 10
    still = st | {"dd_bar5": jnp.full_like(st["dd_bar5"], -1.0),  # held far down, past one good year
                  "dd_n": jnp.where(st["n"] > 0, 10, 0).astype(st["dd_n"].dtype)}
    dead = lambda s0: float(np.asarray(on.run(range(40, 41), state=s0, seed=2)[1])[..., RAW.index("slow")].sum())  # noqa: E731
    assert dead(still) > dead(st)  # five still years read as slow
    with pytest.raises(ValueError, match="slow_mean"):
        _r(10, rep="bins", slow_mean=True)



def _size_params(kinds):
    rows = rates.growth_death_size_rows(kinds)
    return {f"gs{z}_{i}": jnp.asarray(rows[:, z, i]) for z in range(3) for i in range(6)} | {"mort_bg": jnp.zeros(len(kinds))}


def test_deaths_by_growth_and_size_are_the_counts_and_nil_under_seven_cm():
    p = _size_params(["oak"])
    for dbh, share in ((6.9, 0.0), (7.0, 0.1399), (20.0, 0.0793), (40.0, 0.0266)):
        hz = rates.growth_size(None, {"dd": jnp.full(1, 0.065), "dbh": jnp.full(1, dbh)}, p)
        assert float(1 - np.exp(-hz[0])) == pytest.approx(share, abs=1e-6)


def test_a_thin_cell_takes_the_pooled_row_or_the_next_size(monkeypatch):
    birch = lambda: rates.growth_death_size_rows(["birch"])[0]  # noqa: E731
    assert birch()[2] == pytest.approx(np.array(rates.GROWTH_DEATH["birch"]) / 100)
    monkeypatch.setattr(rates, "GROWTH_DEATH_THIN", "next")
    assert birch()[2, 2] == pytest.approx(0.0451) and birch()[2, 0] == pytest.approx(0.1472)
    assert rates.growth_death_size_rows(["pine"])[0][2, 3] == 0.0  # none dead of 83 is a count, not a gap


def test_the_two_growth_tables_are_not_added():
    with pytest.raises(ValueError, match="give one"):
        _r(10, mortality=(*MORT, "growth_size"))


def test_deaths_by_growth_and_size_run_from_bare():
    st, raw, _ = _r(10, mortality=(*MORT[:2], "growth_size")).run(range(30), seed=1)
    assert float(np.asarray(raw)[-1][..., RAW.index("ba")].sum()) > 0
