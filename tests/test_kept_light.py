import importlib.util
from pathlib import Path

import numpy as np
import pytest

from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround
from weald.taxa.library import load

spec = importlib.util.spec_from_file_location("kept", Path(__file__).parents[1] / "tools/light/kept.py")
kept = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kept)

LIBS = ("british15", "british_more", "riparian")
CASES = [(lib, t) for lib in LIBS for t in load(lib).names]


def _model_floor(lib, taxon, canopy, stems=40, dbh=30.0):
    """The full model's floor light for one pure stand of planted stems at dbh, and that stand's basal area."""
    run = runner("individuals", SyntheticGround.sites([{}], patches=1), lib=load(lib), canopy=canopy)
    st = run.init_state(0)
    frac = np.asarray(st["frac"]).reshape(-1)
    c = int(frac.argmax())
    put = np.zeros(frac.size); put[c] = stems
    h = 0.5 * float(np.asarray(run.params["h_max"]).ravel()[run.lib.names.index(taxon)])
    st, _ = run.plant(st, taxon, put.reshape((1, 1, -1)), h, dbh=dbh)
    m = run.model
    f = {k: v[0] for k, v in run.forcing(range(1)).items()}
    area, *_rest = m._rates(st, f, m.live(run.params))
    floor = np.asarray(_rest[3]).ravel()[c]
    a = float(np.asarray(area).ravel()[c])
    return float(floor), stems * np.pi / 4 * (dbh / 100) ** 2 / a * 1e4


@pytest.mark.parametrize("lib,taxon", CASES)
def test_same_as_the_full_model(lib, taxon):
    for canopy, fn in (("weald", kept.floor_light_default), ("forclim1994", kept.floor_light_candidate1)):
        want, ba = _model_floor(lib, taxon, canopy)
        assert fn(taxon, ba, 30.0) == pytest.approx(want, rel=1e-9)


def test_all_taxa_covered():
    assert set(kept.TRAITS) == {t for lib in LIBS for t in load(lib).names}


def test_unknown_taxon_is_an_error():
    with pytest.raises(KeyError):
        kept.floor_light_default("spruce", 30.0, 30.0)
    with pytest.raises(KeyError):
        kept.floor_light_candidate1("spruce", 30.0, 30.0)


def test_more_basal_area_is_darker():
    for fn in (kept.floor_light_default, kept.floor_light_candidate1):
        assert 0 < fn("birch", 30.0, 25.0) < fn("birch", 10.0, 25.0) < 1
