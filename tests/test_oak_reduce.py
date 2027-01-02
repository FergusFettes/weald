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
    for old_hash in ("c9e2930c", "1cf1b502"):
        old = tmp_path / f"{old_hash}.csv"  # a file stored under an older preset name
        old.write_text(path.read_text().replace(HASH, old_hash))
        assert list(summaries(old)) == rows
        other = tmp_path / f"other-{old_hash}.csv"
        other.write_text(old.read_text().replace(",off,", ",high,"))
        output = StringIO()
        with pytest.raises(ValueError, match="Mixed oak presets"):
            write([path, other], output)
        assert not output.getvalue()
    other = tmp_path / "other.csv"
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


def test_oak_script_labels_match_leaf_and_oak(monkeypatch, tmp_path, capsys):
    import numpy as np

    from weald.core.model import RAW
    from weald.processes import rates
    from weald.run.boxes import BOXES, HASH

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments"))
    import oak_directed
    import oak_edge
    import oak_first
    import oak_reduce
    import oak_replay

    monkeypatch.setattr(oak_first, "OLD_OAK", oak_first.OLD_OAK)
    monkeypatch.setattr(oak_first, "OLD_LEAF", oak_first.OLD_LEAF)
    monkeypatch.setattr(oak_first, "CELL", oak_first.CELL)
    monkeypatch.setattr(oak_first, "SLOTS", oak_first.SLOTS)
    monkeypatch.setattr(oak_first, "M", 1)

    a, b, c = rates.LEAF_STEM["birch"]
    birch_measured = c * np.exp(a) * 20.0**b

    def birch_leaf_20(runner):
        i = list(runner.lib.names).index("birch")
        p = runner.model.params0
        return float(p["fol_c2"][i] * p["fol94_a1"][i] * 20.0 ** p["fol94_a2"][i]) / 2

    def oak_young(runner):
        return float(runner.model._young_m2[list(runner.lib.names).index("oak")])

    cases = [
        (lambda: oak_edge.setup("edge", "low", current=True)[:2], HASH, BOXES["leaf_stem"], 0.0046, birch_measured),
        (lambda: oak_edge.setup("edge", "low", current=False)[:2], "c9e2930c", "off", 0.002, 34.8),
        (lambda: oak_directed.setup("edge", "local_high")[:2], "1cf1b502", "off", 0.0046, 34.8),
        (lambda: oak_replay.setup("lakes", "gales"), "c9e2930c", "off", 0.002, 34.8),
    ]
    for build, want_label, want_leaf, want_oak, want_birch in cases:
        r, label = build()
        assert label == want_label and label in oak_reduce.NAMES
        assert r.model.cfg.leaf_stem == want_leaf
        assert oak_young(r) == pytest.approx(want_oak)
        assert birch_leaf_20(r) == pytest.approx(want_birch, abs=0.15)

    # Check the CSV rows written by run() carry the exact label matching their runner.
    def fake_run(r, span, **kw):
        t = len(r.lib.names)
        raw = np.zeros((len(span), 1, 1, 1, t, len(RAW)))
        raw[..., RAW.index("ba")] = 1.0
        area = np.full((len(span), 1, 1, 1), 900.0)
        return None, raw, area

    def check_stdout(invoke, want_label):
        orig_make = oak_first.make
        seen = []

        def wrapped_make(wood, arm, seed):
            r = orig_make(wood, arm, seed)
            r.slot_cap_hit = False
            r.run = lambda span, **kw: fake_run(r, span, **kw)
            seen.append(r)
            return r

        monkeypatch.setattr(oak_first, "make", wrapped_make)
        monkeypatch.setattr(oak_first, "sow", lambda r, wood, seed: None)
        monkeypatch.setattr(oak_edge, "edge_start", lambda r, seed: None)
        invoke()
        rows = list(csv.DictReader(StringIO(capsys.readouterr().out)))
        assert rows and {row["hash"] for row in rows} == {want_label}
        expected_leaf = BOXES["leaf_stem"] if want_label == HASH else "off"
        assert all(r.model.cfg.leaf_stem == expected_leaf for r in seen)

    check_stdout(lambda: oak_edge.run("lakes", "gales", 50, current=True), HASH)
    check_stdout(lambda: oak_edge.run("lakes", "gales", 50, current=False), "c9e2930c")
    check_stdout(lambda: oak_directed.run("lakes", "gales_off", 50, seeds=(1,)), "1cf1b502")
    check_stdout(lambda: oak_replay.run("lakes", "gales", tmp_path, 50), "c9e2930c")
    assert (tmp_path / "c9e2930c-lakes-1.npy").exists()
