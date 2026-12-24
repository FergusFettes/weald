"""Stepping only the stands that can hold trees gives the dense step's results, bit for bit."""

import numpy as np
import pytest

from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround


def both(rep, **kw):
    g = SyntheticGround.landform("island", n=kw.pop("n", 16))
    out = []
    for compact in (False, True):
        run = runner(rep, g, compact=compact, **kw)
        st, raw, area = run.run(range(25), seed=3)
        out.append((st, raw, area))
    return out


def same(a, b):
    (sa, ra, aa), (sb, rb, ab) = a, b
    assert np.array_equal(ra, rb) and np.array_equal(aa, ab)
    for k in sa:
        assert np.array_equal(np.asarray(sa[k]), np.asarray(sb[k])), k


@pytest.mark.parametrize("rep", ["bins", "individuals"])
def test_compact_equals_dense(rep):
    a, b = both(rep, seed_rain=1.0, dispersal="two_dt")
    assert a[1][..., 0].sum() > 0
    same(a, b)


@pytest.mark.parametrize("kw", [dict(draws="binomial"), dict(soil="tracked"), dict(observe="domain"),
                                dict(tiles=(2, 2), dispersal="two_dt", observe="row"), dict(number="expected")])
def test_compact_equals_dense_options(kw):
    same(*both("bins", seed_rain=1.0, **kw))


def test_compact_batch_equals_dense():
    g = SyntheticGround.landform("island", n=12)
    r = [runner("bins", g, compact=c, seed_rain=1.0).run_batch(range(20), seeds=[1, 2]) for c in (False, True)]
    assert np.array_equal(r[0][1], r[1][1])
    for k in r[0][0]:
        assert np.array_equal(np.asarray(r[0][0][k]), np.asarray(r[1][0][k])), k


def test_float32_option():
    g = SyntheticGround.sites([{}], patches=2)
    r64, r32 = (runner("bins", g, seed_rain=1.0, dtype=d).run(range(60)) for d in ("float64", "float32"))
    assert r32[1].dtype == np.float32 and r64[1].dtype == np.float64
    ba = 1  # RAW index of basal area
    assert np.allclose(r32[1][..., ba].sum(), r64[1][..., ba].sum(), rtol=1e-4)


def test_hold_keeps_the_first_year_when_the_fractions_move():
    import jax.numpy as jnp
    from weald.bench.common import runner as _runner
    from weald.run.runner import Runner
    g = SyntheticGround.sites([{}, {}], patches=2)
    base = _runner("bins", g, seed_rain=1.0, number="whole", compact=True)
    run = Runner(base.cfg, base.lib, g, chunk=5, hold=True)
    st = run.init_state(0)
    st = st | {"frac": jnp.asarray(np.asarray(st["frac"])[..., ::-1].copy())}
    _, raw, area = run.run(range(0, 10), state=st)
    assert raw.shape[0] == 10 and area.shape[0] == 10
