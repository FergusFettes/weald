"""Synthetic patch outputs for the two oak experiments."""
import csv
from io import StringIO
from pathlib import Path

import pytest



@pytest.mark.parametrize(("edge", "years"), [(True, 100), (True, 600), (False, 600)])
def test_oak_totals(tmp_path, edge, years, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.oak_reduce import HASH, summaries, write

    path = tmp_path / "arm.csv"
    with path.open("w") as stream:
        out = csv.writer(stream)
        out.writerow("hash wood arm seed year column stems ba felled oak_stems oak_recruits ash_recruits oak_seed pine oak".split())
        for seed in (1, 2, 3):
            for year in range(50, years + 1, 50):
                for col in (range(2, 8) if edge else [0]):
                    # Alternate pure stands. Oak stands have three times the area.
                    oak = col % 2
                    out.writerow([HASH, "edge" if edge else "lakes", "off", seed, year, col,
                                  year, 1 + 2 * oak, 1, oak, 2, 3, 4, 100 * (1 - oak), 100 * oak])
    rows = list(summaries(path))
    stops = [100] if years == 100 else ([100, 300, 600] if edge else [300, 600])
    assert [r["year"] for r in rows] == stops * 3
    if edge and years == 600:
        short = tmp_path / "short.csv"
        short.write_text("\n".join(path.read_text().splitlines()[:-60]))
        with pytest.raises(ValueError, match="Incomplete"):
            list(summaries(short))
    for row in rows:
        assert row["stems"] == row["year"]
        assert row["oak_seed"] == 4 * row["year"] / 50
        assert row["oak"] == (75 if edge else 0)
    old = tmp_path / "old.csv"  # a file stored under the preset's name before oak's number moved
    old.write_text(path.read_text().replace(HASH, "c9e2930c"))
    assert list(summaries(old)) == rows
    other = tmp_path / "other.csv"
    other.write_text(old.read_text().replace(",off,", ",high,"))
    output = StringIO()
    with pytest.raises(ValueError, match="Mixed oak presets"):
        write([path, other], output)
    assert not output.getvalue()
    other.write_text(path.read_text().replace(",off,", ",high,"))
    write([path, other], output)
    assert len(output.getvalue().splitlines()) == 1 + 2 * len(rows)
    old.write_text(path.read_text().replace(HASH, "c9e2930c", 3))  # two presets in one file
    with pytest.raises(ValueError):
        list(summaries(old))
    with path.open("a") as stream:
        stream.write(path.read_text().splitlines()[-1] + "\n")
    with pytest.raises(ValueError):
        list(summaries(path))


@pytest.mark.parametrize("oak_only", [True, False])
def test_split_wind(monkeypatch, oak_only):
    from types import SimpleNamespace

    import numpy as np

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments"))
    from oak_edge import split_wind

    state = {"tx": np.array([[0, 1, 2], [1, 2, 1]])}
    ordinary = SimpleNamespace(taxa=("ash", "oak", "lime"), _gales=lambda s, z: z)
    pulse = SimpleNamespace(_gales=lambda s, z: z + 0.5)
    split_wind(ordinary, pulse, oak_only)
    z = np.array([[0.125], [0.25]])
    oak = np.array([[False, True, False], [True, False, True]])
    np.testing.assert_array_equal(ordinary._gales(state, z), z + 0.5 * (oak if oak_only else ~oak))
