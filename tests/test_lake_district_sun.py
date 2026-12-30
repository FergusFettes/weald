from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.parametrize(
    "weather, reported, expected",
    [
        ("warmth", "runs", "runs"),
        ("sun", "sun", "sun"),
        ("sun", None, None),
        ("warmth", "sun", None),
        ("sun", "runs", None),
        ("warmth", None, None),
        ("unknown", None, None),
        ("external", None, None),
    ],
)
def test_box_ground_checks_evaporation(monkeypatch, weather, reported, expected):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.lake_district_sun import BoxGround, ProfileWeather

    # No weather draw or national store needed for the wrapper.
    forcing = ProfileWeather.__new__(ProfileWeather)
    forcing.evaporation = weather
    if weather == "external":
        forcing = SimpleNamespace(evaporation="sun")
    mg = SimpleNamespace(grid=None, classes=None, static=None, accept=None, weather=forcing, pet_form=reported)
    a = np.ones(1)
    if expected is None:
        with pytest.raises(ValueError, match="pet_form"):
            BoxGround(mg, a, a, a)
    else:
        assert BoxGround(mg, a, a, a).pet_form == expected


def test_undug_streams_south_of_northern_ditch_sample(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.lake_peat import streams

    shape = (724, 2)
    ways = {"upland": np.zeros(shape, bool), "lines": np.full(shape, 300.), "far": np.full(shape, 120.)}
    squares = np.array([713, 722]), np.array([0, 1])
    ways["upland"][713, 0] = True
    np.testing.assert_array_equal(streams(ways, squares), [120., 300.])
    with pytest.raises(ValueError, match="ditch"):
        streams(ways, (np.array([679]), np.array([1])))
    ways["far"][713, 0] = np.nan
    with pytest.raises(ValueError, match="missing distance"):
        streams(ways, squares)


def test_lake_pairs_refuse_capped_duplicate_or_crossed_runs(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.lake_peat import paired

    rows = [
        dict(profile=profile, seed=seed, hit_slot_cap=False, grown_bog=True,
             wold_mapground_pet_form="runs" if profile == "release" else None,
             double_slope=profile == "integration", pet_form="runs" if profile == "release" else "sun")
        for seed in (1, 2, 3) for profile in ("release", "sun_only", "integration")
    ]
    with pytest.raises(ValueError, match="river lines"):
        paired([r | {"site": "breckland"} for r in rows])
    current = [r | {"river_file": "britain-recorded-3f8ee24f.npz", "site": "breckland"} for r in rows]
    with pytest.raises(ValueError, match="crossed"):
        paired(current)
    with pytest.raises(ValueError, match="mixed site"):
        paired([current[0] | {"site": "lakes"}, *current[1:]])
    with pytest.raises(ValueError, match="one run"):
        paired(rows + rows[:1])
    with pytest.raises(ValueError, match="one run"):
        paired(rows[:-1])
    with pytest.raises(ValueError, match="capped"):
        paired([rows[0] | {"hit_slot_cap": True}, *rows[1:]])
    with pytest.raises(ValueError, match="crossed"):
        paired([rows[0] | {"pet_form": "sun"}, *rows[1:]])

    with pytest.raises(ValueError, match="crossed"):
        paired([rows[0], rows[1] | {"wold_mapground_pet_form": "runs"}, *rows[2:]])
    with pytest.raises(ValueError, match="river lines"):
        paired([rows[0] | {"river_file": "britain-recorded-3f8ee24f.npz"}, *rows[1:]])


def test_lake_peat_requires_recorded_river_lines(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.lake_district_sun import river_lines

    assert river_lines(tmp_path, False) is None
    with pytest.raises(FileNotFoundError, match="river lines"):
        river_lines(tmp_path, True)
    folder = tmp_path / "rivers"
    folder.mkdir()
    (folder / "another.npz").touch()
    with pytest.raises(FileNotFoundError, match="river lines"):
        river_lines(tmp_path, True)
    recorded = folder / "britain-recorded-3f8ee24f.npz"
    recorded.touch()
    assert river_lines(tmp_path, True) == recorded


def test_river_lines_alone_require_southern_low_ground(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.lake_peat import lowland_distance

    squares = np.array([947]), np.array([587])
    lines = np.array([300.])
    assert lowland_distance(squares, np.array([46.]), lines) is lines
    for row, high in [(679, 46.), (947, 201.), (947, np.nan)]:
        with pytest.raises(ValueError, match="southern"):
            lowland_distance((np.array([row]), squares[1]), np.array([high]), lines)
    with pytest.raises(ValueError, match="missing"):
        lowland_distance(squares, np.array([46.]), np.array([np.nan]))


def test_breckland_pairs_keep_empty_bog_and_reject_capped_batch(monkeypatch, capsys):
    import json

    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root))
    from experiments.lake_peat import paired

    def runs(name):
        return [json.loads(line) for line in (root / "experiments" / name).read_text().splitlines()]

    with pytest.raises(ValueError, match="capped"):
        paired(runs("breckland_capped.jsonl"))
    rows = runs("breckland_sun.jsonl")
    assert len(rows) == 18
    for end in ("low", "high"):
        paired([r for r in rows if r["young_end"] == end])
        assert "no paired shares" in capsys.readouterr().out
    for r in rows:
        assert r["site"] == "breckland"
        assert r["at"]["200"]["all"] == r["at"]["200"]["off_bog"]
        assert r["ground_diag"]["bog"] is None
