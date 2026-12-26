"""weald's copy of wights.browse (wights 4bcebff) answers wights' own cases, in numpy and in jax."""
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from weald.core.model import RAW
from weald.processes import browse

Z = np.load(Path(__file__).parent / "data" / "browse_cases.npz")
IN = {k[3:]: Z[k] for k in Z.files if k.startswith("in_")}
TREES = [str(t) for t in Z["trees"]]


def answers(z, xp):
    on = browse.offer(z["stems"], z["dbh"], z["height"], z["seedlings"], xp=xp)
    out = {"counted": browse.counted(z["trees"], z["bramble"], xp=xp), "known": browse.known(z["grass_round"]), "offer": on}
    for k, rule in browse.HELD.items():
        eaten = out[f"taken_{k}"] = browse.taken(z["deer"], on.sum(-1), z["crowns"], z["floor"], z["grass"], z["grass_round"], rule, xp=xp)
        out[f"square_{k}"] = eaten * z["land"]
        for name, table in (("scottish", browse.SCOTTISH), ("hainich", browse.HAINICH)):
            bitten = browse.split(eaten, on, xp.asarray([table[t] for t in TREES]), xp=xp)
            out |= {f"{what}_{k}_{name}": v for what, v in browse.effect(bitten, xp=xp).items()}
    return out


@pytest.mark.parametrize("xp", [np, jnp])
def test_copy_answers_wights_cases(xp):
    got = answers({k: xp.asarray(v) for k, v in IN.items()}, xp)  # weald runs jax in float64
    for k in (k[4:] for k in Z.files if k.startswith("out_")):
        np.testing.assert_allclose(np.asarray(got[k]), Z["out_" + k], rtol=1e-9, atol=1e-12, err_msg=k)


class _Deer:
    def __init__(self, inner, deer):
        self.inner, self.grid, self.classes, self.deer = inner, inner.grid, inner.classes, deer

    def static(self):
        return self.inner.static()

    def forcing(self, years):
        return self.inner.forcing(years) | {"deer": np.full((len(years),) + tuple(self.grid.shape), float(self.deer))}

    def accept(self, year, fields):
        pass


def _run(deer, **kw):
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.taxa.library import load

    lib = load("british15").subset(["oak", "birch", "rowan"])
    g = SyntheticGround.sites([{"t_mean": 9.5, "precip": 750}], patches=2)
    r = runner("bins", _Deer(g, deer) if deer is not None else g, lib=lib, seed_rain=1.0, n_bins=6, bin_move="mean", **kw)
    st, o, _ = r.run(range(40), seed=1)
    return r, st, np.asarray(o)


def test_no_deer_is_no_browsing_and_deer_bite():
    _, _, off = _run(None)
    _, _, zero = _run(0.0, browse="middle")
    from weald.core.model import RAW

    keep = [i for i, k in enumerate(RAW) if k not in ("eaten", "offered", "grass", "bitten")]  # the browse readings
    np.testing.assert_array_equal(zero[..., keep], off[..., keep])
    r, st, five = _run(5.0, browse="middle")
    assert not np.array_equal(five, off)
    f = {k: jnp.asarray(v[0]) for k, v in r.forcing(range(40, 41)).items()}
    got = r.model.deer(st, f, r.model.live(r.model.params0))
    assert float(got["eaten"].min()) > 0 and (got["eaten"] <= got["offered"] + 1e-9).all()
    assert float(got["est_scale"].max()) < 1


def test_counted_bramble_takes_biting_off_the_trees_and_is_bitten_itself():
    kw = dict(browse="middle", ground_layer="simple", ground_kinds="ground5", ground_fields=("live", "growth", "cover"))
    r, st, _ = _run(5.0, **kw, browse_bramble="unseen")
    f = {k: jnp.asarray(v[0]) for k, v in r.forcing(range(40, 41)).items()}
    p = r.model.live(r.model.params0)
    unseen = r.model.deer(st, f, p)
    rc, _, _ = _run(5.0, **kw, browse_bramble="counted")
    counted = rc.model.deer(st, f, p)
    assert "bramble_bitten" in counted and float(counted["bramble_bitten"].min()) > 0
    assert float(counted["browse_lost"].sum()) < float(unseen["browse_lost"].sum())


def test_deer_read_grass_by_kind_over_its_months_not_one_month_of_every_kind():
    kw = dict(browse="middle", ground_layer="simple", ground_kinds="ground5", ground_fields=("live", "growth", "cover"))
    r, st, _ = _run(5.0, **kw)
    m = r.model
    f = {k: jnp.asarray(v[0]) for k, v in r.forcing(range(40, 41)).items()}
    got = m.deer(st, f, m.live(m.params0))
    gm = np.asarray(st["gl_month"])[..., list(m.gl_names).index("grass"), :, :]  # (..., C, 12, F)
    cover = gm[..., list(m.cfg.ground_fields).index("cover")].mean(-1)
    assert gm.shape[-2] == 12 and float(cover.max()) > 0
    h, n, pe, _ = m._elements(st, m.live(m.params0))
    frac = np.asarray(st["frac"])
    crown = np.minimum(np.asarray(m._per_taxon(st, n * __import__("weald.processes.rates", fromlist=["x"]).crown_area(h, pe)).sum(-1)) / np.maximum(frac * m.cell_area, 1e-9), 1.0)
    land_c = frac * (1 - np.asarray(m.treeless))
    want = (cover * (1 - crown) * land_c).sum(-1) / np.maximum(land_c.sum(-1), 1e-9)
    np.testing.assert_allclose(np.asarray(got["grass"]), want, rtol=1e-9)


@pytest.mark.parametrize("kw", [dict(), dict(ground_layer="simple", ground_kinds="ground5", ground_fields=("live", "growth", "cover"),
                                            browse_bramble="counted")])
def test_compact_stepping_carries_browsing(kw):
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround

    g = _Deer(SyntheticGround.landform("island", n=10), 8.0)
    out = []
    for compact in (False, True):
        r = runner("bins", g, compact=compact, number="whole", seed_rain=1.0, n_bins=6, bin_move="mean", browse="middle", **kw)
        r.hold, r.bucket = True, 64  # layouts padded with empty stands, as National holds them
        st, raw, area = r.run(range(30), seed=2)
        out.append((st, np.asarray(raw), np.asarray(area)))
    (sa, ra, aa), (sb, rb, ab) = out
    assert ra[..., RAW.index("eaten")].sum() > 0
    np.testing.assert_allclose(rb, ra, rtol=1e-9, atol=1e-9)
    for k in set(sa) - {"gl_age", "gl_here", "gl_ref_age"}:  # these the compact step keeps on stepped stands only, deer or not
        np.testing.assert_allclose(np.asarray(sb[k]), np.asarray(sa[k]), rtol=1e-9, atol=1e-9, err_msg=k)


def test_deer_scale_entry_on_top_of_the_grounds_own_not_over_it():
    r, st, _ = _run(5.0, browse="middle")
    f = {k: jnp.asarray(v[0]) for k, v in r.forcing(range(40, 41)).items()}
    p = r.model.live(r.model.params0)
    _, plain, deer = r.model._browse(st, f, p)
    _, halved, _ = r.model._browse(st, f | {"est_scale": jnp.asarray(0.5)}, p)
    np.testing.assert_allclose(np.asarray(halved["est_scale"]), 0.5 * np.asarray(deer["est_scale"]))
    np.testing.assert_allclose(np.asarray(plain["est_scale"]), np.asarray(deer["est_scale"]))
