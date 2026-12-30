import pytest
import numpy as np

from weald.run.national import blocks, exppow, fftconv, logsech


def test_kernels_integrate_to_one():
    r = np.logspace(-3, 8, 200001)
    for f, ab in ((logsech, (19.709, 0.5853)), (exppow, (49.997, 1.3989)), (exppow, (0.5602, 0.4289))):
        assert abs(np.trapezoid(2 * np.pi * r * f(r, *ab), r) - 1) < 2e-3


def test_fftconv_matches_direct():
    rng = np.random.default_rng(0)
    P, K = rng.random((9, 7)), rng.random((5, 5))
    want = np.zeros_like(P)
    for y in range(9):
        for x in range(7):
            for a in range(-2, 3):
                for b in range(-2, 3):
                    if 0 <= y - a < 9 and 0 <= x - b < 7:
                        want[y, x] += P[y - a, x - b] * K[a + 2, b + 2]
    assert np.allclose(fftconv(P, K), want)


def test_blocks_skip_sea():
    land = np.zeros((10, 10), bool)
    land[1, 1] = land[8, 8] = True
    assert [(b.y0, b.x0, b.ny, b.nx) for b in blocks(10, 10, 4, 4, land)] == [(0, 0, 4, 4), (8, 8, 2, 2)]


def test_fft_disperse_matches_shift():
    import jax.numpy as jnp

    from weald.core.spatial import disperse, kernels

    K, _ = kernels("two_dt", np.array([30.0, 300.0]), 1000.0, 12000.0)
    P = jnp.asarray(np.random.default_rng(1).random((2, 40, 30, 2)) * 1e6)
    for edges in ("closed", "wrapped"):
        a, b = disperse(P, K, edges), disperse(P, K, edges, "fft")
        assert np.allclose(a, b, rtol=1e-6, atol=1e-6 * float(P.max()))


def test_compact_copy_round_trips_a_state():
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.run.national import compact_get, compact_put

    g = SyntheticGround.sites([{}, {"wetness": 0.5}], patches=4)
    st, _, _ = runner("bins", g, n_bins=10, dtype="float32", seed_rain=1.0).run(range(30))
    c = compact_get(st)
    assert {"h", "n"} <= c["led"] and len(c["idx"]) < np.prod(c["lead"])
    back = compact_put(c)
    assert all(np.array_equal(np.asarray(st[k]), np.asarray(back[k])) for k in st)


def test_pack_round_trips_a_host_state():
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.run.national import pack, unpack

    g = SyntheticGround.sites([{}, {"wetness": 0.5}], patches=4)
    st, _, _ = runner("bins", g, n_bins=10, dtype="float32", seed_rain=1.0).run(range(30))
    host = {k: np.asarray(v) for k, v in st.items()}
    back = unpack(pack(host))
    assert all(np.array_equal(host[k], back[k]) for k in host) and pack(pack(host)) is not None


def test_a_loss_lies_on_a_land_cell_that_lost_the_tree():
    from weald.run.events import square_events

    ca0 = np.zeros((100, 100, 1)); ca0[:, :, 0] = 0.5
    ca1 = ca0.copy(); ca1[:, 60:, 0] = 0.0  # the east loses it all: 60-99 drowned, nothing remains to hold the square
    ca1[:, :60, 0] = 0.0
    land1 = np.zeros((100, 100), bool); land1[:, :70] = True
    rows = square_events([(200, ca0, np.ones((100, 100), bool)), (100, ca1, land1)], ["oak"], 0.0, 100_000.0)
    gone = [r for r in rows if r["kind"] == "Tree gone"][0]
    col = int(gone["east"] // 1000)
    assert land1[0, col] and col < 70


def test_far_seed_needs_its_rate():
    import pytest

    from weald.run.national import National
    with pytest.raises(ValueError, match="far_q"):
        National(lambda b: None, 4, 4, 4, 4, np.ones((4, 4), bool), far="logsech")


def test_far_q_by_taxon_overrides_its_way_of_travel():
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.run.national import National
    from weald.taxa.library import load

    lib = load("british15").subset(["birch", "pine", "oak"])
    g = SyntheticGround.sites([{"t_mean": 9.0, "precip": 900}] * 4, patches=2)
    g.seed_add, g.seed_near = None, None
    make = lambda b: runner("bins", g, lib=lib, seed_rain=0.0, dispersal="two_dt", support_m=300.0)  # noqa: E731
    nat = National(make, 4, 4, 4, 4, np.ones((4, 4), bool), far="logsech", far_q={"wind": 1e-3, "birch": 5e-3})
    assert dict(zip(nat.taxa, nat.q)) == {"birch": 5e-3, "pine": 1e-3, "oak": 0.0}


def test_frames_carry_deaths_by_cause_and_light():
    from dataclasses import replace

    from weald.bench.common import runner
    from weald.core.model import CAUSES
    from weald.ground.synthetic import SyntheticGround
    from weald.run.national import BY_SPECIES, National
    from weald.taxa.library import load

    lib = load("british15").subset(["birch", "oak", "pine"])
    g = SyntheticGround.sites([{"t_mean": 9.0, "precip": 900}] * 4, patches=4)

    class Part:
        def __init__(self, b):
            self.part = (slice(b.y0, b.y0 + b.ny), slice(b.x0, b.x0 + b.nx))
            self.grid = replace(g.grid, ny=b.ny, nx=b.nx, land=np.ones((b.ny, b.nx), bool))
            self.classes, self.seed_add, self.seed_near = g.classes, None, None

        def __getattr__(self, k):
            return getattr(g, k)

        def static(self):
            return {k: v[self.part] for k, v in g.static().items()}

        def class_fields(self):
            return {k: v[self.part] for k, v in g.class_fields().items()}

        def forcing(self, years):
            return {k: v[(slice(None),) + self.part] if np.ndim(v) >= 3 else v for k, v in g.forcing(years).items()}

    frames = []
    nat = National(lambda b: runner("bins", Part(b), lib=lib, seed_rain=1.0, dispersal="two_dt", support_m=300.0, observe_light=True), 4, 4, 2, 2, np.ones((4, 4), bool))
    nat.run(range(0, 60), 30, on_frame=lambda y, fr: frames.append(fr | {"lost": fr["lost"].copy(), "lost_sp": fr["lost_sp"].copy()}))
    fr = frames[-1]
    assert fr["lost"].shape == (len(CAUSES), 4, 4) and fr["lost_sp"].shape == (len(BY_SPECIES), 4, 4, 3)
    assert fr["lost"].sum() > 0
    assert ((fr["floor"] > 0) & (fr["floor"] <= 1)).all() and ((fr["gap"] >= 0) & (fr["gap"] <= 1)).all()
    lit_per_ca = fr["lit"].sum((0, 1)) / fr["ca"].sum((0, 1))
    assert ((lit_per_ca > 0) & (lit_per_ca <= 1)).all()
    assert np.allclose(fr["lost_sp"].sum(-1), fr["lost"][[CAUSES.index(c) for c in BY_SPECIES]], rtol=1e-4)


def _browsing_run(seed, seen, **settings):
    from dataclasses import replace

    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.run.national import National
    from weald.taxa.library import load

    lib = load("british15").subset(["birch", "oak", "rowan"])
    g = SyntheticGround.sites([{"t_mean": 9.0, "precip": 900}] * 4, patches=4)

    class Part:
        def __init__(self, b):
            self.part = (slice(b.y0, b.y0 + b.ny), slice(b.x0, b.x0 + b.nx))
            self.grid = replace(g.grid, ny=b.ny, nx=b.nx, land=np.ones((b.ny, b.nx), bool))
            self.classes, self.seed_add, self.seed_near, self.add_fields = g.classes, None, None, {}

        def __getattr__(self, k):
            return getattr(g, k)

        def static(self):
            return {k: v[self.part] for k, v in g.static().items()}

        def forcing(self, years):
            f = {k: v[(slice(None),) + self.part] if np.ndim(v) >= 3 else v for k, v in g.forcing(years).items()}
            seen.append("grass_round" in self.add_fields)
            n = (len(years),) + self.grid.shape
            return f | {"deer": np.full(n, 5.0)} | {k: np.broadcast_to(v, n).copy() for k, v in self.add_fields.items()}

    def make(b):
        return runner("bins", Part(b), lib=lib, seed_rain=1.0, dispersal="two_dt", support_m=300.0, browse="middle", **settings)

    return National(make, 4, 4, 2, 2, np.ones((4, 4), bool), seed=seed, far=False)


def test_block_stems_depend_on_the_national_seed_without_far_founders():
    stems = []
    for seed in (1, 2, 999):
        nat = _browsing_run(seed, [], number="whole", disturbance="reset", disturbance_interval=30.0)
        nat.run(range(20), 20, on_frame=lambda y, fr: stems.append(fr["stems"]))
    for other in stems[1:]:
        assert not np.array_equal(stems[0], other)


def test_browsing_runs_in_blocks_with_grass_round_from_the_whole_map():
    from weald.run.national import grass_round

    seen, frames = [], []
    nat = _browsing_run(0, seen)
    nat.run(range(0, 40), 20, on_frame=lambda y, fr: frames.append(dict(fr)))
    assert any(seen) and not all(seen)  # the first period has no round yet; the second is told it
    fr = frames[-1]
    assert (fr["eaten"] > 0).all() and (fr["eaten"] <= fr["offered"] + 1e-6).all()
    assert fr["bitten"].shape == (4, 4, 3) and ((fr["bitten"] >= 0) & (fr["bitten"] <= 1)).all()
    np.testing.assert_allclose(fr["grass_round"], grass_round(frames[0]["grass"], np.ones((4, 4)), 1000.0), rtol=1e-6)
    assert fr["browse_known"].dtype == bool


@pytest.mark.parametrize("seed", [1, 2, 999])
def test_browsing_resumes_with_the_previous_periods_grass(tmp_path, seed):
    frames = []
    path = tmp_path / "half"
    nat = _browsing_run(seed, [])

    def record(year, frame):
        if year == 20:
            nat.save(path, year)
        else:
            frames.append(frame)

    nat.run(range(40), 20, on_frame=record)
    again = _browsing_run(seed, [])
    start = again.load(path)
    again.run(range(start, 40), 20, on_frame=lambda y, fr: frames.append(fr))
    for key, expected in frames[0].items():
        assert frames[1][key].tobytes() == expected.tobytes(), key
    for original, resumed in zip(nat.bl, again.bl):
        for key, expected in original.state.items():
            assert resumed.state[key].tobytes() == expected.tobytes(), key


def test_old_checkpoints_need_seed_zero_and_browsing_off(tmp_path):
    import pickle

    for nat, reason in [(_browsing_run(0, []), "without grass"), (_counted_run(False, seed=1), "seed zero"),
                        (_counted_run(False), None)]:
        path = tmp_path / "old"
        nat.save(path, 0)
        saved = pickle.loads(path.read_bytes())
        del saved["grass"]
        path.write_bytes(pickle.dumps(saved))
        if reason:
            with pytest.raises(ValueError, match=reason):
                nat.load(path)
        else:
            assert nat.load(path) == 0
            # Old wold_national saved zero even when the arm set its blocks to 1.
            with pytest.raises(ValueError, match="another layout or seed"):
                _counted_run(False, seed=1).load(path)


def test_grass_round_is_the_land_weighted_five_by_five_mean():
    from weald.run.national import grass_round

    grass, land = np.zeros((7, 7)), np.ones((7, 7))
    grass[3, 3], land[0, 0] = 1.0, 0.0
    gr = grass_round(grass, land, 1000.0)
    assert np.isclose(gr[3, 3], 1 / 25) and np.isclose(gr[1, 1], 1 / 15) and gr[0, 6] < 1e-12


def _near_run(taxa, tw=None, near=50.0, into="seed_near", compact=False, years=5):
    from weald.bench.common import runner
    from weald.core.model import RAW
    from weald.ground.synthetic import SyntheticGround
    from weald.taxa.library import load

    lib = load("british15").subset(taxa)
    g = SyntheticGround.sites([{"t_mean": 10.0, "precip": 800}], patches=2)

    class Near:
        def __getattr__(self, k):
            return getattr(g, k)

        def forcing(self, ys):
            f = g.forcing(ys)
            return f | {into: np.full((len(ys),) + g.grid.shape + (len(taxa),), near, np.float32)}

    kw = dict(compact=True, number="whole") if compact else {}
    r = runner("bins", Near(), lib=lib, seed_rain=0.0, n_bins=6, bin_move="mean", **kw)
    if tw is not None:
        r.params = r.params | {"tw_seed": r.params["tw_seed"] * 0 + tw}
    _, o, _ = r.run(range(years), seed=1)
    return np.asarray(o)[..., RAW.index("recruits")]


@pytest.mark.parametrize("compact", [False, True])
def test_neighbour_seed_lands_only_in_a_seed_year(compact):
    assert _near_run(["lime"], 0.0, compact=compact).sum() > 0 and _near_run(["lime"], 1000.0, compact=compact).sum() == 0


def test_neighbour_seed_alike_on_both_paths_and_as_seed_in_for_kinds_without_a_warmth_limit():
    dense, comp = _near_run(["birch", "oak"]), _near_run(["birch", "oak"], compact=True)
    np.testing.assert_allclose(dense, comp, rtol=1e-9)
    np.testing.assert_allclose(dense, _near_run(["birch", "oak"], into="seed_in"), rtol=1e-6)


def test_far_founders_come_from_seed_set_and_neighbours_from_seed_a_seed_year_would_set():
    from dataclasses import replace

    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.run.national import National
    from weald.taxa.library import load

    lib = load("british15").subset(["lime"])
    g = SyntheticGround.sites([{"t_mean": 9.0, "precip": 900}] * 4, patches=2)

    class Part:
        def __init__(self, b):
            self.grid = replace(g.grid, ny=b.ny, nx=b.nx, land=np.ones((b.ny, b.nx), bool))
            self.classes, self.seed_add, self.seed_near = g.classes, None, None

        def __getattr__(self, k):
            return getattr(g, k)

    make = lambda b: runner("bins", Part(b), lib=lib, seed_rain=0.0, dispersal="two_dt", support_m=300.0)  # noqa: E731
    nat = National(make, 8, 8, 4, 4, np.ones((8, 8), bool), far="logsech", far_q={"wind": 1e6, "jay": 1e6, "thrush": 1e6})
    nat.period_len = 10
    nat.Pn[:] = 0.0
    nat.Pn[0, 0] = 1e6  # ripe crowns in a block's corner, in a year that set nothing
    nat.P[:] = 0.0
    inflow = nat._inflow(0)
    assert all(not far.any() for far, _, _ in inflow)  # no founders from seed never set
    assert any(near.any() for _, near, _ in inflow[1:])  # neighbours still hear of the crop, to be gated where it lands


def test_a_far_founder_is_one_young_tree_in_one_stand_not_seed_over_the_square():
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.run.national import FOUNDER_H, National
    from weald.taxa.library import load

    lib = load("british15").subset(["birch", "oak"])
    g = SyntheticGround.landform("island", n=6)
    g.seed_add, g.seed_near = None, None
    make = lambda b: runner("bins", g, lib=lib, seed_rain=0.0, dispersal="two_dt", support_m=300.0)  # noqa: E731
    nat = National(make, 6, 6, 6, 6, np.ones((6, 6), bool), far="logsech", far_q={"wind": 1e6, "jay": 1e-6})
    nat.period_len = 10
    nat.P[:] = 0.0
    nat.P[0, 0, 1] = 1e9  # oak's seed set in one corner
    inflow = nat._inflow(0)
    assert not any(far.any() for far, _, _ in inflow)  # no seed over the square
    fm = nat.far_mask
    assert not fm[..., 0].any()
    r = nat.bl[0].runner
    st0 = r.init_state(0)
    ok = (np.asarray(st0["frac"]) > 0) & (np.asarray(r.model.treeless) == 0)
    want = fm[..., 1] & ok.any(-1)
    assert want.sum() > 1
    assert np.array_equal(nat.far_n > 0, fm)
    st = nat._found(r, st0, nat.far_n, np.random.default_rng(1))
    n = np.asarray(st["n"]).sum(-1)  # (ny, nx, C, T)
    assert n[..., 0].sum() == 0 and 0 < n[..., 1].sum() <= nat.far_n[..., 1].sum()
    assert np.allclose(np.asarray(st["h"])[..., 1, :][np.asarray(st["n"])[..., 1, :] > 0], FOUNDER_H)
    s32 = {k: v.astype(np.float32) if np.issubdtype(np.asarray(v).dtype, np.floating) else v for k, v in st0.items()}
    assert all(np.asarray(v).dtype == np.asarray(s32[k]).dtype for k, v in nat._found(r, s32, nat.far_n, np.random.default_rng(1)).items())


def test_founders_land_in_stands_by_their_share_of_the_square():
    from weald.run.national import National

    class R:
        class model:
            treeless = np.array([1, 0, 0, 0])  # water, then three stands that hold trees

        @staticmethod
        def _plant(st, t, stems, h, **kw):
            return st | {"n": st["n"] + stems}, None

    R.model.plant = R._plant
    ny, nx, S = 40, 40, 4
    frac = np.broadcast_to(np.array([0.1, 0.05, 0.25, 0.6]), (ny, nx, S)).copy()
    st = {"frac": frac, "n": np.zeros((ny, nx, S))}
    fm = np.full((ny, nx, 1), 5.0)
    got = np.asarray(National._found(R, st, fm, np.random.default_rng(3))["n"]).sum((0, 1))
    want = fm.sum() * frac[0, 0] * (1 - R.model.treeless)
    assert np.allclose(got, want, rtol=0.08, atol=fm.sum() * 0.01) and got[0] == 0  # water's tenth lost


def test_far_seed_on_a_wrapped_strip_lands_all_it_sends():
    from weald.run.national import fftconv

    ny, nx, R = 200, 6, 20
    yy, xx = np.mgrid[-R : R + 1, -R : R + 1]
    K = np.exp(-np.hypot(yy, xx) / 6.0)
    K /= K.sum()
    P = np.zeros((ny, nx))
    P[100, 2] = 1.0
    E = fftconv(P, K, wrap_x=True)
    assert np.isclose(E.sum(), 1.0) and fftconv(P, K).sum() < 0.5  # unwrapped, most of it leaves sideways
    wide = np.zeros((ny, 600))
    wide[100, :] = 1.0  # a strip's row of seed, even across x, against a very wide map's middle
    Pe = np.zeros((ny, nx))
    Pe[100, :] = 1.0
    assert np.allclose(fftconv(Pe, K, wrap_x=True), fftconv(wide, K)[:, 297:303], atol=1e-12)


def test_wrap_x_brings_seed_leaving_one_side_in_at_the_other():
    from weald.run.national import National, blocks

    def inflow(wrap):
        nat = object.__new__(National)
        nat.NY, nat.NX, nat.cell_m, nat.far, nat.wrap_x, nat.taxa = 6, 8, 1000.0, False, wrap, ["oak"]
        nat.bl = blocks(6, 8, 6, 4, np.ones((6, 8), bool))
        nat.K, nat.K_rook = np.ones((1, 3, 3)), None
        nat.Pn = np.zeros((6, 8, 1))
        nat.Pn[:, 7] = 1.0  # seed only in the east column, in the east block
        return nat._inflow(0)[0][1][..., 0]  # the west block's neighbour seed

    assert (inflow(False)[:, 0] == 0).all() and (inflow(True)[:, 0] > 0).all() and (abs(inflow(True)[:, 1:3]) < 1e-12).all()


def test_far_seed_counts_the_counted_crop_not_the_models_most():
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.processes import rates
    from weald.run.national import National
    from weald.taxa.library import load

    lib = load("british15").subset(["birch", "oak", "elm"])
    g = SyntheticGround.landform("island", n=6)
    g.seed_add, g.seed_near = None, None
    make = lambda b: runner("bins", g, lib=lib, seed_rain=0.0, dispersal="two_dt", support_m=300.0)  # noqa: E731
    nat = National(make, 6, 6, 6, 6, np.ones((6, 6), bool), far="logsech", far_q={"wind": 1.0, "jay": 1.0})
    crop = dict(zip(nat.taxa, nat.far_crop * nat.seed_m2))
    assert np.isclose(crop["birch"], rates.CROP_COUNTED["birch"]) and np.isclose(crop["oak"], rates.CROP_COUNTED["oak"])
    assert np.isclose(nat.far_crop[nat.taxa.index("elm")], rates.CROP_CUT)
    old = National(make, 6, 6, 6, 6, np.ones((6, 6), bool), far="logsech", far_q={"wind": 1.0}, far_crop="model")
    assert np.all(old.far_crop == 1.0)


def test_far_q_sets_follow_the_share_past_12_km_over_the_group_kernels_and_seeds_a_young_tree():
    from weald.run import national as nt

    mid, hi = nt.far_q_set("middle"), nt.far_q_set("high")
    assert mid["birch"] == pytest.approx(15.0 / 1.13 / 900.0)
    assert mid["oak"] == pytest.approx(0.01 / 1160.0 / 200.0)
    assert hi["ash"] == pytest.approx(0.3 / 1.13 / 1100.0) and mid["elm"] / hi["elm"] == pytest.approx(0.5 / 3.0)
    assert "willow" not in mid and nt.far_q_set("low")["hazel"] == 0.0


def test_far_founders_follow_young_m2_under_counted_young():
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.run.national import National
    from weald.taxa.library import load

    lib = load("british15").subset(["birch", "oak", "juniper"])
    g = SyntheticGround.sites([{"t_mean": 9.0, "precip": 900}] * 4, patches=2)
    g.seed_add, g.seed_near = None, None

    def q(**kw):
        make = lambda b: runner("bins", g, lib=lib, seed_rain=0.0, dispersal="two_dt", support_m=300.0, est_light="score", **kw)  # noqa: E731
        return dict(zip(National(make, 4, 4, 4, 4, np.ones((4, 4), bool), far="logsech", far_q={"wind": 1e-3, "thrush": 2e-3}).taxa,
                        National(make, 4, 4, 4, 4, np.ones((4, 4), bool), far="logsech", far_q={"wind": 1e-3, "thrush": 2e-3}).q))

    from test_shade import todays_quotients
    today = todays_quotients(runner("bins", g, lib=lib, est_light="score", establishment="counted_seed"))
    seed, young = q(establishment="counted_seed"), q(establishment="counted_young", young_m2=today)
    np.testing.assert_allclose([young[k] for k in seed], [seed[k] for k in seed], rtol=1e-9)
    half = q(establishment="counted_young", young_m2=tuple((t, 0.5 * v if t == "oak" else v) for t, v in today))
    np.testing.assert_allclose(half["oak"], 0.5 * seed["oak"], rtol=1e-9)
    assert half["juniper"] == seed["juniper"] == 2e-3


def test_young_m2_alone_needs_no_seeds_per_tree():
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.taxa.library import load
    r = runner("bins", SyntheticGround.sites([{}]), lib=load("british15").subset(["elm", "lime"]), establishment="counted_young",
               est_light="score", young_m2=(("elm", 0.2), ("lime", 0.3)))
    np.testing.assert_allclose(np.asarray(r.model.params0["young_m2"]), [0.2, 0.3])


def test_young_entering_and_capped_leave_water_out():
    import jax.numpy as jnp
    from weald.core.model import RAW
    from weald.run.national import _kept

    raw = np.zeros((2, 1, 1, 2, 3, len(RAW)), np.float32)  # years, ny, nx, C (dry, lake), T
    area = np.broadcast_to(np.array([0.3, 0.7], np.float32), (2, 1, 1, 2)).copy()
    raw[..., 0, 0, RAW.index("floor")] = 0.3 * 0.5  # the dry stand open, floor light 0.5
    raw[..., 0, :, RAW.index("recruits")] = 2.0
    raw[..., 0, 1, RAW.index("capped")] = 0.3
    got = {k: np.asarray(v) for k, v in _kept(jnp.asarray(raw), jnp.asarray(area), False, True, jnp.asarray([1.0, 0.0])).items()}
    np.testing.assert_allclose(got["area_open"] + got["area_under"], 0.3, rtol=1e-6)
    np.testing.assert_allclose(got["area_open"], 0.3, rtol=1e-6)
    np.testing.assert_allclose(got["capped"][..., 1], 0.3, rtol=1e-6)
    np.testing.assert_allclose(got["rec_open"], 2.0, rtol=1e-6)


@pytest.mark.parametrize("ahead", [False, True])
def test_drowned_block_returns_zero_crowns_before_it_emerges(ahead):
    from weald.bench.common import runner
    from weald.ground.contract import SITE_CLASSES
    from weald.ground.synthetic import SyntheticGround
    from weald.run.national import National
    from weald.taxa.library import load

    crowns = {year: np.full((2, 2, len(SITE_CLASSES)), np.nan) for year in (4, 9)}
    lib = load("british15").subset(["birch", "oak"])

    class Part(SyntheticGround):
        block = 5
        seed_near = None

        def forcing(self, years):
            if years.start >= self.block:
                assert np.isfinite(crowns[4]).all(axis=-1).sum() == 4
            return super().forcing(years)

        def accept(self, year, fields):
            cover = fields["crown_cover"]
            assert cover.shape == self.site_fraction.shape
            crowns[year][self.row] = cover

    def make(b):
        ground = Part.sites([{}], patches=2, cell_m=1000.0)
        ground.row = slice(b.y0, b.y0 + 1)
        if b.y0 == 1:
            water = np.zeros_like(ground.site_fraction)
            water[..., SITE_CLASSES.index("water")] = 1
            ground.fraction_schedule = lambda year: water if year < 5 else ground.site_fraction
        return runner("bins", ground, lib=lib, chunk=5, observe="stand", dtype="float32", dispersal="two_dt", support_m=3000.0)

    nat = National(make, 2, 2, 1, 2, np.ones((2, 2), bool), ahead=ahead)
    nat.run(range(10), 5, lambda year, frame: None)
    assert (crowns[4][1] == 0).all()
    assert np.isfinite(crowns[9]).all()
    assert nat.bl[1].state is not None


def _counted_run(ahead, drowned=False, bird=None, **how):
    from dataclasses import replace

    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.run.national import National
    from weald.taxa.library import load

    g = SyntheticGround.sites([{"t_mean": 7.0 + i} for i in range(4)], patches=4, cell_m=1000.0)
    lib = load("british15").subset(["birch", "oak"])

    class Part:
        def __init__(self, b):
            self.sl = (slice(b.y0, b.y0 + b.ny), slice(b.x0, b.x0 + b.nx))
            self.grid, self.classes, self.seed_add, self.seed_near = replace(g.grid, ny=b.ny, nx=b.nx, y0=b.y0, x0=b.x0, land=np.ones((b.ny, b.nx), bool)), g.classes, None, None

        def static(self):
            return {k: v[self.sl] for k, v in g.static().items()}

        def forcing(self, years):
            f = {k: v[(slice(None),) + self.sl] if v.ndim > 2 else v for k, v in g.forcing(years).items()}
            n = (len(years), self.grid.ny, self.grid.nx)
            near = 0.0 if self.seed_near is None else self.seed_near
            f["seed_near"] = np.broadcast_to(near, (*n, 2)).astype("f4")
            if drowned and self.sl[0].start == 2 and years.start < 10:
                f["site_fraction"] = np.zeros_like(f["site_fraction"])
            return f

        def accept(self, year, fields):
            pass

    nat = National(lambda b: runner("bins", Part(b), lib=lib, seed_rain=1.0, chunk=5, dtype="float32", dispersal="two_dt", support_m=3000.0, **({"bird_carry": bird} if bird else {})), 4, 4, 2, 4, np.ones((4, 4), bool), far="logsech", far_q={"wind": 1e3, "jay": 1e3}, **({"state_copy": "compact"} | how), ahead=ahead)
    nat.P[:] = 1e9  # seed on the wing from the start, so founders land
    return nat



def test_the_parts_told_of_a_run_add_up_to_the_whole_of_it():
    import time

    for ahead in (False, True):
        nat = _counted_run(ahead)
        t = time.perf_counter()
        nat.run(range(10), 5, lambda y, f: time.sleep(0.05))
        whole = time.perf_counter() - t
        assert -0.01 < nat.timing["not clocked"] < 0.05 * whole and abs(sum(nat.timing.values()) - whole) < 0.05 and nat.timing["frames written"] >= 0.1 and nat.timing["far founders planted"] > 0
        assert ("ground forcing" in nat.beside, "waiting for fields" in nat.timing) == (ahead, ahead)



@pytest.mark.parametrize("drowned", [False, True])
def test_fields_cut_ahead_give_the_same_trees_to_the_bit(drowned):
    got = []
    for ahead in (False, True):
        nat, kept = _counted_run(ahead, drowned), []
        nat.run(range(25), 5, lambda y, f: kept.append({k: np.array(v) for k, v in f.items()}))
        got.append(kept)
    assert len(got[0]) == 5 and got[0][-1]["ba"].sum() > 0 and (got[0][0]["ba"][2:].sum() == 0) == drowned
    for a, b in zip(*got):
        assert set(a) == set(b) and all(np.array_equal(a[k], b[k]) for k in a)



def test_founders_set_down_in_one_compiled_step_stand_as_when_planted_kind_by_kind():
    import jax.numpy as jnp

    from weald.run.national import FOUNDER_H, National, compact_put

    nat = _counted_run(False)
    nat.run(range(20), 5)
    r = nat.bl[0].runner
    st = compact_put(nat.bl[0].state)
    fm = np.random.default_rng(3).integers(0, 4, (2, 4, 2))
    got = National._found(r, st, fm, np.random.default_rng(5))
    rng, want, frac = np.random.default_rng(5), st, np.asarray(st["frac"], np.float64)
    pv = np.concatenate([frac, np.clip(1 - frac.sum(-1, keepdims=True), 0, None)], -1)
    pv /= pv.sum(-1, keepdims=True)
    for t in range(2):
        stems = rng.multinomial(fm[..., t], pv)[..., :-1] * ((frac > 0) & (np.asarray(r.model.treeless) == 0))
        new, _ = r.model.plant(want, t, jnp.asarray(stems, st["n"].dtype), FOUNDER_H)
        want = {k: v.astype(st[k].dtype) for k, v in new.items()}
    assert float(want["n"].sum()) > float(st["n"].sum())
    assert all(np.array_equal(got[k], want[k]) for k in want)


def test_blocks_kept_squeezed_on_the_card_give_the_same_trees_also_after_a_save(tmp_path):
    import jax

    from weald.run.national import unpack

    def dense(nat):
        return [unpack(nat._packed(b.state)) for b in nat.bl]

    was, now = _counted_run(False), _counted_run(False, state_copy="kept")
    was.run(range(20), 5)
    now.run(range(10), 5)
    assert all(isinstance(v, jax.Array) for v in now.bl[0].state["fields"].values())
    now.save(tmp_path / "half", 10)
    again = _counted_run(False, state_copy="kept")
    for n, y0 in ((now, 10), (again, again.load(tmp_path / "half"))):
        n.run(range(y0, 20), 5)
        for a, b in zip(dense(was), dense(n)):
            assert a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)


def _founder_land(rep, kinds=("birch",), squares=10, **extra):
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.taxa.library import load
    g = SyntheticGround.sites([{}] * squares, patches=squares, cell_m=1000.0)
    kw = (dict(patch_m2=900.0, vigour_sd=0.1) if rep == "individuals" else dict(n_bins=10, bin_move="mean")) | extra  # classes speak for the stand
    return runner(rep, g, lib=load("british15").subset(list(kinds)), seed_rain=0.0, establishment="counted_seed", est_light="score",
                  disturbance_interval=None, dispersal="none", **kw)


def _told(r, st):
    import jax.numpy as jnp
    sp = np.asarray(r.model.speaks(jnp.asarray(st["frac"])))
    n = np.asarray(st["n"], float)
    return float((n.reshape(*sp.shape, -1) * sp[..., None]).sum())


def test_a_weighted_founder_tells_one_tree_where_an_unweighted_one_tells_a_patch_or_none():
    from weald.run.national import National
    r = _founder_land("individuals")
    st0 = r.init_state(0)
    fm = np.ones((*st0["frac"].shape[:2], 1))
    w = National._found(r, st0, fm, np.random.default_rng(1), weighted=True)
    assert _told(r, w) == pytest.approx(fm.sum(), rel=1e-5)  # one each, every square
    u = National._found(r, st0, fm, np.random.default_rng(1))
    import jax.numpy as jnp
    sp = float(np.asarray(r.model.speaks(jnp.asarray(st0["frac"]))).max())
    assert _told(r, u) % 1 != 0 or _told(r, u) == 0 or _told(r, u) >= sp * 0.99  # each lands whole, speaking for its patch, or not at all


def test_founders_over_many_squares_tell_as_with_classes():
    from weald.run.national import National
    ri, rb = _founder_land("individuals", squares=30), _founder_land("bins", squares=30)
    si, sb = ri.init_state(0), rb.init_state(0)
    fm = np.random.default_rng(4).poisson(2.0, (*si["frac"].shape[:2], 1)).astype(float)
    wi = National._found(ri, si, fm, np.random.default_rng(2), weighted=True)
    wb = National._found(rb, sb, fm, np.random.default_rng(2), weighted=True)
    assert _told(ri, wi) == pytest.approx(_told(rb, wb), rel=1e-5) == pytest.approx(fm.sum(), rel=1e-5)


def test_a_weighted_founders_young_come_as_one_trees_would_in_classes():
    import weald.run.national as nt
    from weald.core.model import RAW
    old = nt.FOUNDER_H
    nt.FOUNDER_H = 14.0  # a tree already fruiting, so its young show inside the test
    try:
        young = {}
        for rep in ("individuals", "bins"):
            # Open-ground birch reaches ~650 stems on 900 m2 by year 15; 256 slots truncates ~20% of recruits.
            r = _founder_land(rep, squares=30, **({"slots": 1024} if rep == "individuals" else {}))
            st = r.init_state(0)
            fm = np.ones((*st["frac"].shape[:2], 1))
            st = nt.National._found(r, st, fm, np.random.default_rng(3), weighted=True)
            raw = np.asarray(r.run(range(15), state=st, seed=1)[1])
            assert not r.slot_cap_hit
            young[rep] = float(raw[..., RAW.index("recruits")].sum())
    finally:
        nt.FOUNDER_H = old
    assert young["bins"] > 0 and young["individuals"] == pytest.approx(young["bins"], rel=0.2), young


def test_weighted_founders_match_classes_in_first_generation_survival_and_seed():
    import weald.run.national as nt
    from weald.core.model import RAW
    old = nt.FOUNDER_H
    nt.FOUNDER_H = 14.0
    try:
        out = {}
        for rep in ("individuals", "bins"):
            r = _founder_land(rep, squares=30, est_cap=0.0, **({"vigour_sd": 0.0} if rep == "individuals" else {}))
            st = r.init_state(0)
            fm = np.ones((*st["frac"].shape[:2], 1))
            st = nt.National._found(r, st, fm, np.random.default_rng(3), weighted=True)
            raw = np.asarray(r.run(range(15), state=st, seed=1)[1])
            stems = float(raw[-1, ..., RAW.index("stems")].sum())
            seeds = float(raw[..., RAW.index("seeds")].sum())
            mean_h = float(raw[-1, ..., RAW.index("nh")].sum()) / stems
            out[rep] = (stems, seeds, mean_h)
    finally:
        nt.FOUNDER_H = old
    for a, b, tol in zip(out["individuals"], out["bins"], (0.02, 0.02, 1e-6)):
        assert a == pytest.approx(b, rel=tol), out


def test_three_thousand_founders_of_a_new_kind_tell_three_thousand_and_hold_one_slot_a_stand():
    from weald.run.national import National
    r = _founder_land("individuals")
    st0 = r.init_state(0)
    sp = np.asarray(r.model.speaks(jnp_asarray(st0["frac"])))
    fm = np.full((*st0["frac"].shape[:2], 1), 3000.0)
    w = National._found(r, st0, fm, np.random.default_rng(1), weighted=True)
    ok = (np.asarray(st0["frac"]) > 0) & (np.asarray(r.model.treeless) == 0)
    held = np.asarray(w["n"] > 0).sum(-1)
    assert _told(r, w) == pytest.approx(fm.sum(), rel=1e-5)
    assert (held[ok] == np.ceil(3000 / sp[ok])).all()  # two whole patch trees and one slot for the rest


def jnp_asarray(x):
    import jax.numpy as jnp
    return jnp.asarray(x)


def test_birch_founders_raining_on_fruiting_oaks_leave_the_oaks_young_as_without_them():
    from weald.core.model import RAW
    from weald.run.national import National
    young = {}
    for arm in ("none", "thinned", "weighted"):
        r = _founder_land("individuals", kinds=("birch", "oak"), squares=10)
        st, _ = r.plant(r.init_state(0), "oak", np.full(r.init_state(0)["frac"].shape, 40.0), 16.0, seed=1)
        got, rng = 0.0, np.random.default_rng(9)
        for y0 in (0, 25, 50):
            if arm != "none":
                fm = np.zeros((*st["frac"].shape[:2], 2)); fm[..., 0] = 1000.0
                st = National._found(r, st, fm, rng, year=y0, weighted=arm == "weighted")
            st, raw, _ = r.run(range(y0, y0 + 25), state=st, seed=1)
            got += float(np.asarray(raw)[..., RAW.index("recruits")][..., 1].sum())
        young[arm] = got
    assert young["none"] > 0 and young["weighted"] == pytest.approx(young["none"], rel=0.25), young


def test_a_tall_slot_counting_for_a_sliver_of_a_tree_is_not_the_woods_top():
    r = _founder_land("individuals", squares=2)
    h = jnp_asarray(np.array([[22.0, 6.0, 5.0, 0.0]]))
    n = jnp_asarray(np.array([[1 / 4444, 1.0, 1.0, 0.0]]))
    top, k = r.model._canopy(h, n)
    assert float(top[0]) == pytest.approx(5.5, rel=1e-3) and float(k[0]) == pytest.approx(2.0, rel=1e-3)  # the sliver still counts as its sliver


def test_lumped_young_of_rare_founders_tell_as_classes_and_take_hold_in_more_squares_sooner():
    import weald.run.national as nt
    from weald.core.model import RAW
    old = nt.FOUNDER_H
    nt.FOUNDER_H = 14.0
    try:
        young, where = {}, {}
        for rep, lump in (("bins", None), ("individuals", None), ("individuals", 0.03)):  # oak: few young a founder
            r = _founder_land(rep, ("oak",), squares=30) if lump is None else _founder_land_lump(lump)
            st = r.init_state(0)
            fm = np.ones((*st["frac"].shape[:2], 1))
            st = nt.National._found(r, st, fm, np.random.default_rng(3), weighted=True)
            raw = np.asarray(r.run(range(15), state=st, seed=1)[1])[..., RAW.index("recruits")]
            young[rep, lump] = float(raw.sum())
            where[rep, lump] = float((raw.sum(0).reshape(raw.shape[1], raw.shape[2], -1).sum(-1) > 0).mean())
    finally:
        nt.FOUNDER_H = old
    assert young["individuals", 0.03] == pytest.approx(young["bins", None], rel=0.2), (young, where)
    assert where["individuals", 0.03] > 5 * where["individuals", None], where


def _founder_land_lump(p):
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.taxa.library import load
    g = SyntheticGround.sites([{}] * 30, patches=30, cell_m=1000.0)
    return runner("individuals", g, lib=load("british15").subset(["oak"]), seed_rain=0.0, establishment="counted_seed", est_light="score",
                  disturbance_interval=None, dispersal="none", patch_m2=900.0, vigour_sd=0.1, young_lump=p)


def test_young_lump_refuses_classes_and_bad_sizes():
    from weald.ground.synthetic import SyntheticGround
    from weald.bench.common import runner
    from weald.taxa.library import load
    g = SyntheticGround.sites([{}], patches=1)
    for kw in (dict(rep="bins", young_lump=0.1), dict(rep="individuals", young_lump=1.5), dict(rep="individuals", young_lump=0.0)):
        rep = kw.pop("rep")
        with pytest.raises(ValueError, match="young_lump"):
            runner(rep, g, lib=load("british15").subset(["birch"]), **kw)


def _lump_land(lump, kinds=("hazel", "oak"), squares=20, cell_m=1000.0, patch=900.0, seed_rain=2e-4):
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.taxa.library import load
    g = SyntheticGround.sites([{}] * squares, patches=squares, cell_m=cell_m)
    return runner("individuals", g, lib=load("british15").subset(list(kinds)), seed_rain=seed_rain, establishment="counted_seed", est_light="score",
                  disturbance_interval=None, dispersal="none", patch_m2=patch, vigour_sd=0.1, young_lump=lump)


def test_beside_a_sprout_the_young_come_whole_as_without_lumps(monkeypatch):
    import jax.numpy as jnp
    from weald.core.model import RAW, Model
    real = Model.phase_b
    monkeypatch.setattr(Model, "phase_b", lambda self, state, *a, **k: real(self, state | {"sprouts": jnp.full(state["n"].shape[:-1] + (2,), 0.999999, state["n"].dtype)}, *a, **k))
    got = {}
    for lump in (None, 0.1):
        r = _lump_land(lump)
        got[lump] = np.asarray(r.run(range(1), state=r.init_state(0), seed=1)[1], float)[..., RAW.index("recruits")].sum()
    assert got[0.1] == pytest.approx(got[None], rel=1e-9), got


def test_a_kind_with_a_whole_tree_on_the_patch_enters_whole_and_p_is_never_under_one_tree():
    r = _lump_land(0.1, kinds=("oak",))
    st = r.init_state(0)
    st, _ = r.plant(st, "oak", np.where(np.asarray(st["frac"]) > 0, 1.0, 0.0), 1.3)
    st2, _, _ = r.run(range(3), state=st, seed=1)
    n = np.asarray(st2["n"])
    assert not ((n > 0) & (n < 1)).any()
    r = _lump_land(0.03, kinds=("oak",), cell_m=30.0, patch=900.0)  # the patch speaks for itself: a part is a whole tree
    st2, _, _ = r.run(range(20), state=r.init_state(0), seed=1)
    n = np.asarray(st2["n"])
    assert not ((n > 0) & (n < 1)).any()


@pytest.mark.parametrize("weighted", [True, False])
def test_founders_planted_in_one_compiled_step_are_those_planted_one_by_one(weighted, monkeypatch):
    from weald.run import national
    from weald.run.national import National
    monkeypatch.setattr(national, "SOW_STANDS", 64)  # several batches, the last one padded
    r = _founder_land("individuals", kinds=("birch", "oak", "elm"), squares=10)
    a = b = r.plant(r.init_state(0), "oak", np.full(r.init_state(0)["frac"].shape, 250.0), 12.0, seed=1)[0]  # nearly full stands: some founders find no place
    draw = np.random.default_rng(8)
    for k, year in enumerate((0, 25, 50)):  # none, a few and thousands; kinds new to a stand and kinds already there
        fm = draw.choice([0.0, 1.0, 40.0, 5000.0], size=(*a["frac"].shape[:2], 3))
        a = National._found(r, a, fm, np.random.default_rng(k), year=year, seed=7, weighted=weighted, compiled=False)
        b = National._found(r, b, fm, np.random.default_rng(k), year=year, seed=7, weighted=weighted)
        assert a.keys() == b.keys() and float(np.asarray(a["n"]).sum()) > 0
        for q in a:
            assert np.asarray(a[q]).dtype == np.asarray(b[q]).dtype and np.array_equal(np.asarray(a[q]), np.asarray(b[q])), (q, year)


def test_full_stands_are_counted_among_those_that_can_bear_trees():
    from weald.run.national import _crowded
    n = jnp_asarray(np.array([[[1.0, 0.2], [1.0, 0.0], [1.0, 1.0], [1.0, 1.0]]]))  # full, not full, no ground, treeless
    assert np.asarray(_crowded(n, jnp_asarray(np.array([[0.5, 0.3, 0.0, 0.2]])), jnp_asarray(np.array([0.0, 0.0, 0.0, 1.0])))).tolist() == [1, 2]


def test_founders_refuse_a_tree_field_they_would_not_set():
    from weald.run.national import National
    r = _founder_land("individuals", squares=2)
    st = r.init_state(0)
    fm = np.full((*st["frac"].shape[:2], 1), 50.0)
    with pytest.raises(ValueError, match="age"):
        National._found(r, st | {"age": st["h"]}, fm, np.random.default_rng(1), weighted=True)


def test_area_door_is_ground_lit_over_each_kinds_bar():
    import jax.numpy as jnp
    from weald.core.model import RAW
    from weald.run.national import _kept
    raw = np.zeros((1, 1, 1, 2, 2, len(RAW)))
    raw[..., 0, 0, RAW.index("floor")] = 300.0 * 0.1  # stand area x floor light
    raw[..., 1, 0, RAW.index("floor")] = 500.0 * 0.01
    area = np.array([[[[300.0, 500.0]]]])
    out = _kept(jnp.asarray(raw), jnp.asarray(area), False, True, None, jnp.asarray([0.05, 0.005]))
    assert np.asarray(out["area_door"]).tolist() == [[[300.0, 800.0]]]


def test_near_kernel_reaches_its_support_on_cells_under_a_km_and_keeps_its_cap_on_squares():
    from weald.core.spatial import kernels
    assert kernels("two_dt", [30.0], 1000.0, 12000.0)[1] == 12
    assert kernels("two_dt", [30.0], 4000.0, 12000.0)[1] == 4
    K, R = kernels("two_dt", [300.0], 100.0, 12000.0)
    assert R == 121 and K.shape == (1, 243, 243)
    d = np.hypot(*np.meshgrid(np.arange(-R, R + 1), np.arange(-R, R + 1))) * 100.0
    assert K[0][(d > 1300) & (d < 11900)].sum() > 0  # seed lands between 1.2 and 12 km


def test_a_far_kernel_cut_to_the_map_lands_the_same_seed():
    """Cells smaller than the squares make the full table far larger than the map; what cannot land on it need not be worked."""
    from weald.run.national import FAR_GROUPS, far_kernel

    ab = FAR_GROUPS["logsech"]["wind"]
    P = np.random.default_rng(0).random((9, 14))
    whole = far_kernel("logsech", *ab, 4000.0, 12000.0, 120.0)
    cut = far_kernel("logsech", *ab, 4000.0, 12000.0, 120.0, (8, 13))
    assert whole.shape == (61, 61) and cut.shape == (17, 27)
    np.testing.assert_allclose(fftconv(P, cut), fftconv(P, whole), rtol=1e-9, atol=1e-18)
    row = far_kernel("logsech", *ab, 4000.0, 12000.0, 120.0, (8, None))
    np.testing.assert_allclose(fftconv(P, row, wrap_x=True), fftconv(P, whole, wrap_x=True), rtol=1e-9, atol=1e-18)
    assert far_kernel("logsech", *ab, 4000.0, 12000.0, 120.0, (40, 40)).shape == whole.shape  # never past its own reach


@pytest.mark.parametrize("compiled", [True, False])
def test_a_second_weighted_founder_on_a_patch_holding_only_a_sliver_adds_its_share_not_a_whole_tree_or_none(compiled):
    from weald.run.national import National
    r = _founder_land("individuals", squares=10)
    st = r.init_state(0)
    fm = np.ones((*st["frac"].shape[:2], 1))
    once = National._found(r, st, fm, np.random.default_rng(1), weighted=True, compiled=compiled)
    for k in range(4):  # every draw of the second landing tells the same: one more founder's share, not luck
        twice = National._found(r, once, fm, np.random.default_rng(10 + k), year=25, weighted=True, compiled=compiled)
        assert _told(r, twice) == pytest.approx(2 * fm.sum(), rel=1e-5)


def test_a_checkpoint_carries_each_block_s_weather_means_and_an_old_one_is_refused(tmp_path):
    import pickle

    import pytest

    now = _counted_run(False)
    now.run(range(10), 5)
    for b in now.bl:
        b.runner._hist = {"t_cold": {y: np.full(b.runner.grid.shape, float(y), np.float32) for y in range(5, 10)}}
    now.save(tmp_path / "half", 10)
    again = _counted_run(False)
    assert again.load(tmp_path / "half") == 10
    for a, b in zip(now.bl, again.bl):
        h0, h1 = a.runner._hist["t_cold"], b.runner._hist["t_cold"]
        assert h0.keys() == h1.keys() and all(np.array_equal(h0[y], h1[y]) and h0[y].dtype == h1[y].dtype for y in h0)
    d = pickle.load(open(tmp_path / "half", "rb"))
    del d["hist"]
    pickle.dump(d, open(tmp_path / "old", "wb"))
    with pytest.raises(ValueError, match="running means"):
        _counted_run(False).load(tmp_path / "old")


def test_a_stem_planted_at_the_recruits_height_has_the_recruits_width():
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.processes import rates
    from weald.taxa.library import load
    r = runner("individuals", SyntheticGround.sites([{}], patches=1), lib=load("british15").subset(["birch"]), patch_m2=900.0, growth_state="diameter")
    st, _ = r.plant(r.init_state(), "birch", np.full(r.init_state()["frac"].shape, 3.0), rates.H0)
    h, n, pe, _ = r.model._elements(st, r.model.live(r.params))
    d = np.asarray(rates.stem_dbh(h, pe))[np.asarray(n) > 0]
    np.testing.assert_allclose(d, rates.D_REC, rtol=1e-6)


def test_rooks_carry_seed_out_of_a_block_onto_open_ground_beyond_it():

    from weald.run.national import fftconv

    nat = _counted_run(False, bird="high")
    m = nat.bl[0].runner.model
    oak = m.taxa.index("oak")
    assert nat.K_rook is not None and float(np.asarray(m.rook_share)[oak]) > 0
    nat.period_len, nat.far = 5, False
    nat.Pn[:] = 0.0
    nat.Pn[1, 1, oak] = 1e6  # in the first block (rows 0-1)
    _, s, rook = nat._inflow(0)[1]  # the second block, rows 2-3
    whole = fftconv(nat.Pn[..., oak], nat.K[oak] + nat.K_rook[oak])[2:4] / nat.cell_m**2
    np.testing.assert_allclose(s[..., oak] + rook[..., oak], whole, rtol=1e-5, atol=1e-9)
    assert rook[..., oak].sum() > 0 and not rook[..., m.taxa.index("birch")].any()
    nat.far = "logsech"
    nat.run(range(5), 5)  # the field reaches the step
    assert "seed_near_rook" in nat.bl[1].runner.near


def test_a_checkpoint_carries_the_waters_memory_beside_the_trees_and_refuses_two_years():
    import pickle
    import tempfile
    from pathlib import Path

    class Water:
        def __init__(self):
            self.said = None

        def save(self, path, year):
            Path(path).write_text(str(year))

        def load(self, path):
            self.said = Path(path).name
            return int(Path(path).read_text())

    with tempfile.TemporaryDirectory() as d:
        ck = Path(d) / "state.pkl"
        nat = _counted_run(False)
        nat.water = Water()
        nat.run(range(10), 5, checkpoint=ck, every=5)
        assert sorted(p.name for p in Path(d).iterdir()) == ["state.pkl", "state.pkl.water.10", "state.pkl.water.5"]
        nat.run(range(10, 15), 5, checkpoint=ck, every=5)  # only the last pair is kept
        assert sorted(p.name for p in Path(d).iterdir()) == ["state.pkl", "state.pkl.water.10", "state.pkl.water.15"]
        again = _counted_run(False)
        again.water = Water()
        assert again.load(ck) == 15 and again.water.said == "state.pkl.water.15"
        (Path(d) / "state.pkl.water.15").write_text("10")
        with pytest.raises(ValueError, match="the water at 10"):
            _counted_run(False).__class__.load(again, ck)
        with pytest.raises(ValueError, match="water's memory"):
            _counted_run(False).load(ck)  # a ground without one
        with open(ck, "rb") as fh:
            assert pickle.load(fh)["water"] == "state.pkl.water.15"


def test_a_kept_state_is_compact_in_every_field_even_where_an_empty_stand_holds_a_thing_and_carries_no_padding():
    import jax.numpy as jnp

    from weald.run.national import compact_get, compact_put

    rng = np.random.default_rng(0)
    frac = np.zeros((3, 4, 2)); frac[0, 0, 0] = frac[1, 2, 1] = 0.5
    n = np.zeros((3, 4, 2, 5)); n[0, 0, 0, :2] = 1.0; n[1, 2, 1, 0] = 2.0
    vig = np.zeros((3, 4, 2, 5)); vig[0, 0, 0] = rng.normal(size=5); vig[2, 3, 0] = rng.normal(size=5)  # an empty stand stepped as padding
    st = {"frac": jnp.asarray(frac), "n": jnp.asarray(n), "vig": jnp.asarray(vig)}
    for stay in (True, False):
        c = compact_get(st, stay=stay)
        assert c["led"] == {"n", "vig"} and len(c["idx"]) == 3
        assert all(np.shape(c["fields"][k])[0] == 3 for k in c["led"])
        back = compact_put(c)
        for k in ("frac", "n", "vig"):
            assert np.array_equal(np.asarray(back[k]), np.asarray(st[k])), k


def test_a_value_every_empty_stand_carries_is_copied_whole_and_keeps_no_stand():
    import jax.numpy as jnp

    from weald.run.national import compact_get, compact_put

    frac = np.zeros((3, 4, 2)); frac[0, 0, 0] = frac[1, 2, 1] = 0.5
    n = np.zeros((3, 4, 2, 5)); n[0, 0, 0, :2] = 1.0; n[1, 2, 1, 0] = 2.0
    soil = np.arange(24.0).reshape(3, 4, 2) + 1  # soil's age, in every stand
    st = {"frac": jnp.asarray(frac), "n": jnp.asarray(n), "soil": jnp.asarray(soil)}
    for stay in (True, False):
        c = compact_get(st, stay=stay)
        assert c["led"] == {"n"} and len(c["idx"]) == 2
        back = compact_put(c)
        for k in st:
            assert np.array_equal(np.asarray(back[k]), np.asarray(st[k])), k


def test_an_empty_slot_carries_no_vigour():
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.taxa.library import load

    g = SyntheticGround.sites([{"t_mean": 9.0, "precip": 800}] * 4, patches=2, cell_m=30.0)
    r = runner("individuals", g, lib=load("british15").subset(["birch", "oak"]), seed_rain=1.0, slots=256, vigour_sd=0.1, patch_m2=900.0)
    st, _, _ = r.run(range(30), seed=1)
    n, vig = np.asarray(st["n"]), np.asarray(st["vig"])
    assert (n > 0).any() and (vig[n > 0] != 0).any() and not vig[n <= 0].any()


def test_observe_entry_gives_counted_entry_link_by_link():
    from weald.bench.common import runner
    from weald.core.model import RAW
    from weald.ground.synthetic import SyntheticGround
    from weald.taxa.library import load

    g = SyntheticGround.sites([{"t_mean": 9.0, "precip": 800}] * 4, patches=2, cell_m=30.0)
    for room in (None, 0.15):
        r = runner("individuals", g, lib=load("british15").subset(["birch", "hazel"]), seed_rain=1.0, slots=256, patch_m2=900.0,
                   establishment="counted_young", young_m2=(("birch", 0.38), ("hazel", 0.11)), entry_room=room,
                   observe_entry=True, observe_due=True)
        _, raw, _ = r.run(range(20), seed=1)
        c = {k: np.asarray(raw)[..., RAW.index(k)].sum() for k in ("e_seed", "e_offer", "e_room", "e_light", "e_fit", "due")}
        assert c["e_seed"] > 0 and c["e_offer"] >= c["e_room"] >= c["e_light"] >= c["e_fit"] > 0
        assert np.isclose(c["e_fit"], c["due"], rtol=1e-6)


def test_young_shade_light_kills_only_the_shade_intolerant_class_and_its_own_pair_changes_nothing():
    from weald.bench.common import runner
    from weald.core.model import RAW
    from weald.ground.synthetic import SyntheticGround
    from weald.taxa.library import load

    g = SyntheticGround.sites([{"t_mean": 9.0, "precip": 800}] * 4, patches=2, cell_m=30.0)
    lib = load("british15").subset(["birch", "elm"])
    kw = dict(seed_rain=1.0, slots=256, patch_m2=900.0, establishment="counted_young", young_m2=(("birch", 0.38), ("elm", 0.036)),
              young_light="counted", young_p0=0.05, young_m=10.0, mortality=("background_max_age", "slow_growth_forclim", "shade_young"))
    out = {}
    for name, extra in (("none", {}), ("same", {"young_shade_light": (0.05, 10.0)}), ("hard", {"young_shade_light": (0.30, 3.0)})):
        _, raw, _ = runner("individuals", g, lib=lib, **kw, **extra).run(range(120), seed=1)
        out[name] = np.asarray(raw)
    assert np.array_equal(out["none"], out["same"])
    st = RAW.index("stems")
    b0, b1 = (out[k][..., 0, st].sum() for k in ("none", "hard"))
    assert b1 < b0


def test_esc_climate_slows_growth_by_the_worse_of_warmth_and_wind_and_never_stops_it():
    import jax.numpy as jnp
    from weald.processes import rates

    p = {"esc_w_vs": jnp.asarray([975.0]), "esc_w_u": jnp.asarray([575.0]), "esc_d_vs": jnp.asarray([14.0]), "esc_d_u": jnp.asarray([18.0])}
    s = lambda at5, dams: np.asarray(rates.esc_share(jnp.full((1, 1, 1), at5), jnp.full((1, 1, 1), dams), p)).ravel()  # noqa: E731
    assert np.allclose(s(1500, 10), 1.0)
    assert np.isclose(s(775, 10)[0], rates.ESC_SHARE[1]) and np.isclose(s(1500, 16)[0], rates.ESC_SHARE[1])
    assert np.isclose(s(300, 30)[0], rates.ESC_SHARE[2])
    assert s(700, 17)[0] == min(s(700, 10)[0], s(1500, 17)[0])
    nf = lambda at5, dams: np.asarray(rates.esc_share(jnp.full((1, 1, 1), at5), jnp.full((1, 1, 1), dams), p, False)).ravel()  # noqa: E731
    assert np.isclose(nf(775, 10)[0], s(775, 10)[0]) and nf(300, 10)[0] == 0.0 and nf(1500, 30)[0] == 0.0 and 0 < nf(440, 10)[0] < rates.ESC_SHARE[2]
    xs = [s(a, 12)[0] for a in range(300, 1300, 10)]
    assert all(b >= a for a, b in zip(xs, xs[1:])) and max(np.diff(xs)) < 0.05


def test_esc_climate_rates_every_kind_or_names_its_lender(monkeypatch):
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.processes import rates
    from weald.taxa.library import load

    g = SyntheticGround.sites([{"t_mean": 6.0, "precip": 1400}])
    lib = load("british15+british_more+riparian")
    assert rates.ESC_WARM.keys() == rates.ESC_WIND.keys()
    assert rates.ESC_WARM.keys().isdisjoint(rates.ESC_LOANS)
    p = runner("bins", g, lib=lib, esc_climate=True).model.params0
    for i, kind in enumerate(lib.names):
        donor = rates.ESC_LOANS.get(kind, kind)
        for key, table in (("esc_w", rates.ESC_WARM), ("esc_d", rates.ESC_WIND)):
            assert (p[key + "_vs"][i], p[key + "_u"][i]) == table[donor]
    for cold, windy in ((0, 10), (1800, 30)):
        assert np.allclose(rates.esc_share(cold, windy, p, False), 0)
    monkeypatch.delitem(rates.ESC_LOANS, "holly")
    with pytest.raises(ValueError, match="esc_climate.*holly"):
        runner("bins", g, lib=lib, esc_climate=True)


def test_esc_climate_off_by_default_changes_nothing_and_on_needs_dams():
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.taxa.library import load

    g = SyntheticGround.sites([{"t_mean": 6.0, "precip": 1400}] * 2, patches=1, cell_m=30.0)
    lib = load("british15").subset(["birch", "pine"])
    with pytest.raises(ValueError, match="dams"):
        runner("bins", g, lib=lib, esc_climate=True).run(range(2), seed=1)


def test_exposure_height_caps_stature_by_worrells_share_and_needs_it_from_the_ground():
    import jax.numpy as jnp
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.processes import rates
    from weald.taxa.library import load

    assert rates.worrell_share(350.0, 30.0, None, 0, 14.0) == 1.0
    assert np.isclose(rates.worrell_share(450.0, 30.0, None, 0, 14.0), (14.0 - 3.2) / 14.0)
    assert rates.worrell_share(2000.0, 0.0, None, 1, 14.0) == 0.0
    assert float(rates.stature_cap(jnp.asarray(30.0), jnp.asarray(2.0), 0.5)) == 30.0
    assert np.isclose(float(rates.stature_cap(jnp.asarray(30.0), jnp.asarray(0.25), 0.5)), 15.0)
    g = SyntheticGround.sites([{"t_mean": 8.0, "precip": 1000}] * 2, patches=1, cell_m=30.0)
    with pytest.raises(ValueError, match="gyc_share"):
        runner("bins", g, lib=load("british15").subset(["birch"]), exposure_height=True).run(range(2), seed=1)


def test_height_growth_split_keeps_height_on_the_table_curve_and_needs_individuals():
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.taxa.library import load

    g = SyntheticGround.sites([{"t_mean": 8.0, "precip": 1000}] * 2, patches=1, cell_m=30.0)
    lib = load("british15").subset(["pine"])
    with pytest.raises(ValueError, match="split"):
        runner("bins", g, lib=lib, height_growth="split")
    r = runner("individuals", g, lib=lib, height_growth="split", seed_rain=0.0, est_cap=0.0, disturbance="none")
    assert np.isfinite(np.asarray(r.model.params0["kg_split"])).all()
    assert "th_b" in r.model.params0


def test_open_pace_puts_the_lone_oak_on_whites_core_diameter_and_needs_split():
    from weald.processes import rates

    b, c = rates.top_height_params(["oak"], [40.0])
    kg = rates.kg_open(40.0, 0.4, b[0], c[0], 80, 64.0)
    kg2 = rates.kg_open(40.0, 0.4, b[0], c[0], 80, 32.0)
    assert 0 < kg2 < kg
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.taxa.library import load
    g = SyntheticGround.sites([{"t_mean": 8.0, "precip": 1000}] * 2, patches=1, cell_m=30.0)
    with pytest.raises(ValueError, match="open_pace"):
        runner("individuals", g, lib=load("british15").subset(["oak"]), open_pace=True)


def test_seedling_step_moves_seedlings_up_and_out_and_loses_the_lost():
    import jax.numpy as jnp
    from weald.processes import rates

    S = len(rates.SEEDLING_EDGES) - 1
    sdl = jnp.zeros(S).at[0].set(10.0)
    new, out = rates.seedling_step(sdl, jnp.full(S, 0.15), jnp.full(S, 0.1))
    assert np.isclose(float(new.sum() + out), 9.0) and np.isclose(float(new[1]), 4.5) and np.isclose(float(new[2]), 4.5)
    new, out = rates.seedling_step(jnp.zeros(S).at[S - 1].set(2.0), jnp.full(S, 0.1), jnp.zeros(S))
    assert np.isclose(float(out), 2.0)
    assert np.isclose(float(rates.seedling_shade(jnp.asarray(0.2), jnp.asarray(rates.SEEDLING_SHADE["pine"]))), 0.49)


def test_seedling_bite_reaches_the_stage_through_the_runner():
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.processes import rates
    from weald.taxa.library import load

    S = len(rates.SEEDLING_EDGES) - 1
    g = SyntheticGround.sites([{"t_mean": 9.0, "precip": 1200}] * 2, patches=1, cell_m=30.0)
    lib = load("british15").subset(["birch", "pine", "rowan"])
    base = g.forcing
    def bitten(years):
        f = base(years)
        lead = np.shape(f["site_fraction"])
        return f | {"seedling_bitten": np.ones(lead + (3, S))}
    g.forcing = bitten
    r = runner("individuals", g, lib=lib, seed_rain=50.0, disturbance="none", seedling_stage=True)
    st, _, _ = r.run(range(6), state=r.init_state(0), seed=1)
    sdl = np.asarray(st["sdl"])
    assert sdl[..., 0].sum() > 0 and sdl[..., 1:].sum() == 0
    assert np.asarray(st["n"]).sum() == 0
