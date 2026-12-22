import numpy as np

from weald.bench.common import runner
from weald.ground.patched import Patched
from weald.ground.synthetic import SyntheticGround


def test_one_patch_is_the_ground_unchanged():
    g = SyntheticGround.sites([{}], patches=2)
    a = runner("bins", g, seed_rain=1.0).run(range(5), seed=1)[1]
    b = runner("bins", Patched(g, 1), seed_rain=1.0).run(range(5), seed=1)[1]
    assert np.array_equal(np.asarray(a), np.asarray(b))


def test_patches_split_area_and_differ():
    g = SyntheticGround.sites([{}], patches=1)
    run = runner("individuals", Patched(g, 3), seed_rain=1.0)
    st, raw, area = run.run(range(30), seed=1)
    ba = np.asarray(raw)[-1][..., 1].sum(-1)  # (ny, nx, C*3)
    a = np.asarray(area)[-1]
    np.testing.assert_allclose(a.sum(-1), runner("individuals", g, seed_rain=1.0).run(range(1), seed=1)[2][-1].sum(-1))
    c = int(a.reshape(-1, a.shape[-1]).sum(0).argmax()) // 3 * 3  # the first patch of the largest class
    assert ba[..., c].sum() > 0 and not np.allclose(ba[..., c], ba[..., c + 1])  # own draws per patch
