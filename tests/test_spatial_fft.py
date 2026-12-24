import jax.numpy as jnp
import numpy as np

from weald.core.spatial import _even_size, disperse


def test_no_seed_of_one_kind_lands_as_another_at_any_size():
    assert [_even_size(n) for n in (177, 331, 332, 308)] == [180, 336, 336, 320]
    K = np.zeros((4, 7, 7))
    K[:, 3, 3], K[:, 3, 4], K[:, 4, 3] = 0.8, 0.1, 0.1
    for ny, nx in ((37, 21), (36, 20)):
        P = np.zeros((ny, nx, 4), "f4")
        P[..., 0] = np.random.default_rng(0).random((ny, nx)) * 1e3
        by_fft, by_shift = (np.asarray(disperse(jnp.asarray(P), K, "absorbing", m)) for m in ("fft", "shift"))
        assert by_fft[..., 1:].max() == 0
        np.testing.assert_allclose(by_fft, by_shift, rtol=1e-4, atol=1e-2)
