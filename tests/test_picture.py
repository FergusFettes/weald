"""scripts/picture.py draws a tiny stand and a tiny map without falling over. Skipped without matplotlib: uv run --with matplotlib --extra tiles pytest tests/test_picture.py"""
import sys
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import picture  # noqa: E402


def drawn(path):
    return path.read_bytes().startswith(b"\x89PNG")


@pytest.mark.parametrize("start", ["bare", "planted"])
def test_a_stand(tmp_path, start):
    out = tmp_path / "stand.png"
    picture.main([str(out), "--site", "rannoch", "--years", "10", "--cells", "1", "--deer", "5", "--start", start])
    assert drawn(out)


def test_a_map(tmp_path):
    pytest.importorskip("tifffile")
    from test_tiles import store
    root, _ = store(tmp_path, ny=2, nx=3)
    out = tmp_path / "map.png"
    picture.main([str(out), "--store", str(root), "--bbox", "0", "0", "3000", "2000", "--years", "10", "--species", "pine", "birch", "--deer", "5"])
    assert drawn(out)


def test_a_store_needs_its_box(tmp_path):
    with pytest.raises(SystemExit):
        picture.main([str(tmp_path / "x.png"), "--store", "somewhere"])
