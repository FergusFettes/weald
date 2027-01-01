"""Synthetic patch outputs for the two oak experiments."""
import csv
from pathlib import Path

import pytest



@pytest.mark.parametrize("edge", [True, False])
def test_oak_totals(tmp_path, edge, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments.oak_reduce import HASH, summaries

    path = tmp_path / "arm.csv"
    with path.open("w") as stream:
        out = csv.writer(stream)
        out.writerow("hash wood arm seed year column stems ba felled oak_stems oak_recruits ash_recruits oak_seed pine oak".split())
        for seed in (1, 2, 3):
            for year in range(50, 101 if edge else 601, 50):
                for col in (range(2, 8) if edge else [0]):
                    # Alternate pure stands. Oak stands have three times the area.
                    oak = col % 2
                    out.writerow([HASH, "edge" if edge else "lakes", "off", seed, year, col,
                                  year, 1 + 2 * oak, 1, oak, 2, 3, 4, 100 * (1 - oak), 100 * oak])
    rows = list(summaries(path))
    assert len(rows) == (3 if edge else 6)
    for row in rows:
        assert row["stems"] == row["year"]
        assert row["oak_seed"] == 4 * row["year"] / 50
        assert row["oak"] == (75 if edge else 0)
    with path.open("a") as stream:
        stream.write(path.read_text().splitlines()[-1] + "\n")
    with pytest.raises(ValueError):
        list(summaries(path))
