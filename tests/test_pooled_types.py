"""Synthetic invariants for true reduced-taxon functional types (T = K)."""
import jax.numpy as jnp
import numpy as np


def test_identical_species_pooling_invariance(monkeypatch):
    """Pooling m identical species with multiplicity scaling matches m separate species exactly."""
    monkeypatch.syspath_prepend("experiments")
    from kinds import stands
    from pooled_types import build_strip_runner
    from seed_pools import ring

    from weald.core.spatial import kernels
    from weald.processes import browse
    from weald.taxa.library import Library, load

    lib = load("british15")
    beech = lib.taxa["beech"]
    lib3 = Library("b3", {"b0": beech, "b1": beech, "b2": beech})
    r_full = stands(lib3, np.ones((1, 3), bool), 3, compact=False)
    k, _ = kernels("two_dt", r_full.params["disp_m"], 30., 150.)
    paths = ring(k, 3)

    r3, _ = build_strip_runner(r_full, [[0], [1], [2]], paths, number="continuous")
    r1, _ = build_strip_runner(r_full, [[0, 1, 2]], paths, number="continuous")

    s3, _, _ = r3.run(range(100), seed=1, state=r3.init_state())
    s1, _, _ = r1.run(range(100), seed=1, state=r1.init_state())
    np.testing.assert_allclose(np.asarray(s1["n"]).sum(-2), np.asarray(s3["n"]).sum(-2), rtol=1e-11, atol=1e-11)

    # Also verify browsing multiplies est_scale cleanly across pooled multiplicity.
    for r, st in ((r3, s3), (r1, s1)):
        orig = r.ground.forcing

        def bitten(years, orig=orig, T=r.model.T):
            f = orig(years)
            eff = browse.effect(np.full((*f["seed_in"].shape[:-1], 1, T), .75))
            return f | eff | {"est_scale": f["est_scale"] * eff["est_scale"]}

        r.ground.forcing = bitten
    b3, _, _ = r3.run(range(100, 105), seed=1, state=s3)
    b1, _, _ = r1.run(range(100, 105), seed=1, state=s1)
    np.testing.assert_allclose(np.asarray(b1["n"]).sum(-2), np.asarray(b3["n"]).sum(-2), rtol=1e-11, atol=1e-11)


def test_collapse_conserves_stems_crown_and_seed(monkeypatch):
    """Age-100 state collapse conserves bins, total initial crown area and mature seed crop."""
    monkeypatch.syspath_prepend("experiments")
    from kinds import stands
    from pooled_types import build_strip_runner, collapse_state, partitions
    from seed_pools import ring

    from weald.core.spatial import kernels
    from weald.taxa.library import load

    lib = load("british15")
    r_ref = stands(lib, np.ones((1, 15), bool), 3, compact=False)
    k, _ = kernels("two_dt", r_ref.params["disp_m"], 30., 150.)
    paths = ring(k, 3)
    parts = partitions(r_ref, lib)

    r15, _ = build_strip_runner(r_ref, parts[0], paths)
    st100, _, _ = r15.run(range(30), seed=36, state=r15.init_state())

    # K=15 must match active parameters of british15 exactly.
    for key in ("h_max", "d_max", "kg_g1", "ca_coef", "h_mat", "seed_m2", "kdrtol", "kddmin94", "kla94", "kly94"):
        np.testing.assert_allclose(r15.params[key], r_ref.params[key], rtol=1e-12, atol=1e-12)

    # Collapse to K=4 trait groups and check conservation and finite heights.
    r4, _ = build_strip_runner(r_ref, parts[11], paths)
    st4, p4, c_err, s_err, _ = collapse_state(st100, r15, r4, parts[11])
    assert c_err < 1e-12
    assert s_err < 1e-12
    np.testing.assert_allclose(np.asarray(st4["n"]).sum(-2), np.asarray(st100["n"]).sum(-2), rtol=1e-12, atol=1e-12)
    h4 = np.asarray(st4["h"])
    assert (h4 < np.asarray(p4["h_max"])[:, None]).all()
    assert jnp.isfinite(st4["n"]).all() and jnp.isfinite(st4["h"]).all()


def test_coarsen_shares_and_expressibility(monkeypatch):
    """Coarsened shares match exact sums and beech_solo flags merged groups."""
    monkeypatch.syspath_prepend("experiments")
    from pooled_types import coarsen_shares, group_ids

    gids = group_ids([[0, 1], [2, 3, 4], list(range(5, 15))], n=15)
    area = np.zeros((2, 15))
    area[0, 0] = 3.0
    area[0, 1] = 1.0
    area[0, 2] = 6.0
    sh = coarsen_shares(area, gids, 3)
    np.testing.assert_allclose(sh[0], [0.4, 0.6, 0.0, 0.0])
    np.testing.assert_allclose(sh[1], [0.0, 0.0, 0.0, 1.0])


def test_paired_rng_slot_ids_preserve_unmerged_streams(monkeypatch):
    """Unmerged taxa keep bit-identical RNG hashes when earlier taxa merge."""
    monkeypatch.syspath_prepend("experiments")
    from kinds import stands
    from pooled_types import build_strip_runner, partitions
    from seed_pools import ring

    from weald.core import rng as weald_rng
    from weald.core.spatial import kernels
    from weald.taxa.library import load

    lib = load("british15")
    r_ref = stands(lib, np.ones((1, 15), bool), 3, compact=False)
    k, _ = kernels("two_dt", r_ref.params["disp_m"], 30., 150.)
    paths = ring(k, 3)
    parts = partitions(r_ref, lib)

    r15, _ = build_strip_runner(r_ref, parts[0], paths)
    r14, _ = build_strip_runner(r_ref, parts[1], paths)  # merges elm(4) + ash(7)
    ch = weald_rng.cell_hash(r15.gcell, 37, 100, 1)

    # K=15 matches raw element_hash bit-for-bit.
    h_raw = weald_rng.element_hash(ch, (1, 15, 40))
    h15 = r15.model._eh(ch, (15, 40), None)
    np.testing.assert_array_equal(np.asarray(h15), np.asarray(h_raw))

    # Beech (full idx 8 -> arm-1 idx 7) keeps exact bit-identical draws for bins and recruits.
    h14 = r14.model._eh(ch, (14, 40), None)
    np.testing.assert_array_equal(np.asarray(h14[:, :, 0, 7]), np.asarray(h15[:, :, 0, 8]))
    hr15 = r15.model._eh(ch, (15,), None)
    hr14 = r14.model._eh(ch, (14,), None)
    np.testing.assert_array_equal(np.asarray(hr14[:, :, 0, 7]), np.asarray(hr15[:, :, 0, 8]))

