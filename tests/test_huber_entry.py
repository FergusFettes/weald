import numpy as np

from weald.bench.common import runner
from weald.core.model import RAW
from weald.ground.synthetic import SyntheticGround
from weald.taxa.library import load

SITE = [dict(t_mean=9.0, precip=1000.0)]
ORDER = ["oak", "beech", "pine", "ash", "lime", "birch"]


def _entry(k, est, rep="bins", years=10):
    g = SyntheticGround.sites(SITE, patches=8)
    run = runner(rep, g, lib=load("british15").subset(ORDER[:k]), seed_rain=1.0, establishment=est)
    _, raw, area = run.run(range(years), seed=1)
    raw, a = np.asarray(raw), np.asarray(area).reshape(years, -1).sum(1)
    return (raw[..., RAW.index("recruits")].reshape(years, -1).sum(1) / a * 1e4).mean()


def test_total_does_not_grow_with_the_species_list():
    one, six = _entry(1, "huber2019_shared"), _entry(6, "huber2019_shared")
    assert one > 100 and abs(six - one) / one < 0.5


def test_little_seed_means_few_saplings_when_seeded():
    g = SyntheticGround.sites(SITE, patches=8)
    lib = load("british15").subset(["oak"])
    lo = runner("bins", g, lib=lib, seed_rain=0.01, establishment="huber2019_seeded").run(range(10), seed=1)[1]
    hi = runner("bins", g, lib=lib, seed_rain=10.0, establishment="huber2019_seeded").run(range(10), seed=1)[1]
    r = RAW.index("recruits")
    assert np.asarray(lo)[..., r].sum() < 0.05 * np.asarray(hi)[..., r].sum()


def test_no_seed_no_share():
    from weald.processes import rates
    import jax.numpy as jnp
    T = 2
    drv = {"est_ok": jnp.ones((1, T)), "ef_huber": jnp.ones((1, T)), "dr_site": jnp.zeros((1, T)),
           "dd_site": jnp.full((1, T), 2000.0)}
    p = {"kly94": jnp.asarray([3.0, 3.0])}
    n = rates.huber_recruits(jnp.ones(1), drv, p, jnp.full(1, 900.0), jnp.zeros(1), jnp.asarray([[0.5, 0.0]]),
                             jnp.zeros(1), jnp.full(1, 0.5), whole=False)
    assert float(n[0, 1]) == 0.0 and float(n[0, 0]) > 0


def test_sapling_dbh_noise_splits_a_single_cohort():
    from weald.core.model import RAW  # noqa: F401
    from weald.processes import rates
    g = SyntheticGround.sites(SITE, patches=2)
    out = {}
    for sd in (0.0, 0.1):
        run = runner("individuals", g, lib=load("british15").subset(["pine"]), seed_rain=1.0,
                     establishment="huber2019_shared", disturbance_interval=None, sapling_dbh_sd=sd)
        st, *_ = run.run(range(15), seed=1)
        h, n, pe, _ = run.model._elements(st, run.model.live(run.params))
        d = np.asarray(rates.stem_dbh(h, pe))[np.asarray(n) > 0]
        out[sd] = len(np.unique(d.round(6)))
    assert out[0.0] <= 15 < 50 < out[0.1]


def test_cohort_entry_plants_every_stem_due_when_slots_run_short():
    g = SyntheticGround.sites(SITE, patches=4)
    lib = load("british15").subset(["oak", "ash", "beech"])
    out = {}
    for slots in (16, 1024):
        run = runner("individuals", g, lib=lib, seed_rain=1.0, establishment="huber2019_shared", slots=slots,
                     cohort_sizes=20, sapling_dbh_sd=0.1, disturbance_interval=None)
        st, raw, _ = run.run(range(40), seed=3)
        rec = np.asarray(raw)[..., RAW.index("recruits")]
        first = int(np.argmax(rec.reshape(40, -1).sum(1) > 0))
        out[slots] = rec[first].sum(), first
    assert out[16][1] == out[1024][1] and out[16][0] == out[1024][0] > 0


def test_cohort_plant_puts_all_stems_in_one_slot():
    g = SyntheticGround.sites(SITE, patches=2)
    run = runner("individuals", g, lib=load("british15").subset(["pine", "oak"]), slots=8, cohort_sizes=20,
                 est_cap=0.0)
    st = run.init_state(0)
    st, a = run.plant(st, "pine", np.full(g.grid.shape, 500.0), height=15.0, dbh=20.0)
    st, b = run.plant(st, "oak", np.full(g.grid.shape, 30.0), height=15.0, dbh=20.0)
    cells = g.grid.shape[0] * g.grid.shape[1]
    assert np.asarray(a).sum() == 500 * cells and np.asarray(b).sum() == 30 * cells
