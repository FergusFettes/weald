import numpy as np
import pytest

from weald.bench.common import runner, taxa
from weald.core.model import CAUSES, RAW
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates


def wood(rep, **kw):
    g = SyntheticGround.sites([{}], patches=1, cell_m=30.0)
    return runner(rep, g, lib=taxa(["ash", "pine"]), seed_rain=0.0, dispersal="none",
                  disturbance_interval=None, **kw)


def test_dieback_then_ten_years_of_fall_and_decay(tmp_path):
    options = dict(mortality=("ash_dieback",), disease="high")
    r = wood("individuals", dead_wood=True, **options)
    off = wood("individuals", **options)
    for seed in (1, 2, 3):
        st = off.init_state(0)
        assert "standing" not in st
        st, _ = off.plant(st, "ash", 300 * (np.asarray(st["frac"]) > 0), 12.0, dbh=15.0, seed=seed)
        _, base, _ = off.run(range(1), state=st, seed=seed)
        st, raw, _ = r.run(range(1), state=r.init_state(0) | st, seed=seed)
        np.testing.assert_array_equal(raw, base)
        deaths = np.asarray(raw)[..., RAW.index("disease")].sum()
        assert deaths > 0
        initial = deaths * rates.STEM_FORM * np.pi * (15 / 200) ** 2 * 12
        out = r.dead_wood(st)
        assert out["standing"][..., r.lib.names.index("ash"), 1].sum() == pytest.approx(initial)
        assert out["volume"].sum() == pytest.approx(initial)
        assert out["fraction_standing"].max() == 1
        # Isolate the pulse. Remove survivors as harvested stems.
        st, _ = r.clear(st, 1.0)
        if seed == 1:
            r.save(st, tmp_path / "ash.npz")
            st = r.load(tmp_path / "ash.npz")
        st, _, _ = r.run(range(1, 11), state=st, seed=seed)
        out = r.dead_wood(st)
        up = np.exp(-0.13)
        down = np.exp(-0.06)
        fallen = np.exp(-0.03) - up
        assert out["standing"].sum() == pytest.approx(initial * up**10)
        assert out["lying"].sum() == pytest.approx(initial * fallen * (down**10 - up**10) / (down - up))
        assert out["fraction_standing"].max() == pytest.approx(initial * up**10 / out["volume"].sum())
        assert out["volume"].sum() + out["decayed"].sum() == pytest.approx(initial)


class Shock(SyntheticGround):
    def forcing(self, years):
        shape = (len(years), *self.grid.shape)
        return super().forcing(years) | {
            "burned": np.full(shape, 0.5), "fire_intensity": np.full(shape, 3000.), "gust": np.full(shape, 80.)
        }


def test_fire_then_storm_and_reset_count_each_stem_once():
    g = Shock.sites([{}], patches=1, cell_m=30.)
    r = runner("bins", g, lib=taxa(["ash", "pine"]), dead_wood=True, number="expected",
               bin_move="mean", mortality=(), disturbance="storm+fire", storm_rule="quine")
    st = r.init_state()
    dbh = np.array([8.0, 35.0])
    for kind, d in zip(r.lib.names, dbh):
        st, _ = r.plant(st, kind, np.full(g.grid.shape, 10.), 16., dbh=d)
    fields = g.forcing(range(1))
    fields["scour"] = np.ones_like(fields["site_fraction"])
    st, raw, _ = r.run(range(1), state=st, fields=fields)
    by = {c: raw[..., RAW.index(c)].reshape(-1, 2).sum(0) for c in CAUSES}
    assert all(by[c].sum() > 0 for c in ("burnt", "felled", "reset"))
    np.testing.assert_allclose(sum(by.values()), [10., 10.])
    v = rates.STEM_FORM * np.pi * (dbh / 200) ** 2 * 16
    out = r.dead_wood(st)
    for key, count in (("standing", by["burnt"] + by["reset"]), ("lying", by["felled"])):
        np.testing.assert_allclose(out[key].reshape(-1, 2, 3).sum(0), (v * count)[:, None] * np.eye(3)[[0, 2]])


def test_flood_moves_old_wood_and_adds_drowned_stems_at_patch_scale():
    g = SyntheticGround.sites([{}], patches=1, cell_m=60.)
    first = np.zeros((*g.grid.shape, 5))
    first[..., 1:3] = (0.75, 0.25)
    second = first.copy()
    second[..., 1:3] = (0.25, 0.75)
    g.fraction_schedule = lambda year: first if year == 0 else second
    r = runner("individuals", g, lib=taxa(["ash", "pine"]), mortality=(), patch_m2=900.,
               dead_wood=True, seed_rain=0., disturbance_interval=None)
    st = r.init_state()
    st, _ = r.plant(st, "ash", 60. * (first == 0.75), 12., dbh=15.)
    st["lying"] = st["lying"].at[..., 1, 1, 0].set(1.)
    st, raw, _ = r.run(range(1, 2), state=st)
    out = r.dead_wood(st)
    scale = second * 4
    flood = raw[..., RAW.index("flood")].sum()
    assert flood == pytest.approx(120)
    assert (out["standing"].sum((-2, -1)) * scale).sum() == pytest.approx(flood * rates.STEM_FORM * np.pi * (15 / 200)**2 * 12)
    assert ((out["lying"] + out["decayed"]).sum((-2, -1)) * scale).sum() == pytest.approx(3.)
    assert out["lying"][..., 2, 1, 0].item() == pytest.approx(2 / 3 * np.exp(-0.04))


@pytest.mark.parametrize("rep", ["bins", "individuals"])
def test_drowned_stems_enter_water_then_age_without_changing_compact_light(rep):
    g = SyntheticGround.sites([{}], patches=1, cell_m=30.)
    first = np.zeros((*g.grid.shape, 5))
    first[..., 0:2] = 0.5
    second = first.copy()
    second[..., 1] = 0.
    second[..., 4] = 0.5
    g.fraction_schedule = lambda year: first if year == 0 else second
    options = dict(lib=taxa(["ash", "pine"]), mortality=(), seed_rain=0., dispersal="none",
                   disturbance_interval=None, observe_light=True, number="whole", bin_move="mean")
    r = runner(rep, g, dead_wood=True, **options)
    off = runner(rep, g, **options)
    for seed in (1, 2, 3):
        st, _ = r.plant(r.init_state(), "ash", 10. * (first > second), 12., dbh=15., seed=seed)
        st, raw, _ = r.run(range(1, 2), state=st, seed=seed)
        for field in ("flood", "deaths"):
            assert raw[..., RAW.index(field)].sum() == pytest.approx(10)
        initial = 10 * rates.STEM_FORM * np.pi * (15 / 200)**2 * 12
        ash = r.lib.names.index("ash")
        assert st["standing"][..., 4, ash, 1].item() == pytest.approx(initial)
        assert st["n"].sum() == 0
        base = {k: st[k] for k in off.init_state()}
        _, expected, _ = off.run(range(2, 4), state=base, seed=seed)
        st, actual, _ = r.run(range(2, 4), state=st, seed=seed)
        np.testing.assert_array_equal(actual, expected)
        assert st["standing"][..., 4, ash, 1].item() == pytest.approx(initial * np.exp(-0.26))
        assert sum(st[k].sum() for k in ("standing", "lying", "decayed")) == pytest.approx(initial)
