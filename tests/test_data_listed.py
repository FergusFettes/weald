"""Every data file in the repository is named, with its licence, in checks/data/README.md."""

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
CODE = {".py", ".md", ".sh", ".toml", ".lock", ".yml", ".yaml", ".html", ".typed", ".cff"}  # .yaml: taxa, records and settings give a source to every value
PLAIN = {"LICENSE", ".gitignore", ".python-version"}


def _unlisted(files, page):
    """Files that are neither code nor named in the page, by path, by a folder ending in /, or by name alone for those of checks/data."""
    named = set(re.findall(r"`([^`\s]+)`", page))
    folders = tuple(n for n in named if n.endswith("/") and n != "checks/data/")
    data = [f for f in files if Path(f).suffix not in CODE and Path(f).name not in PLAIN]
    return [f for f in data if f not in named and f.removeprefix("checks/data/") not in named and not f.startswith(folders)]


def test_every_data_file_is_listed_with_its_licence():
    git = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z", "--cached", "--others", "--exclude-standard"], capture_output=True, text=True)
    if git.returncode:
        pytest.skip("not a git checkout")
    left = _unlisted([f for f in git.stdout.split("\0") if f and (ROOT / f).exists()], (ROOT / "checks/data/README.md").read_text(encoding="utf-8"))
    assert not left, f"say where these are from and under what licence, in checks/data/README.md: {left}"


def test_an_unlisted_file_is_caught():
    page = "`a.csv` `tools/x/` `checks/data/`"
    assert _unlisted(["checks/data/a.csv", "tools/x/b.csv", "src/c.py"], page) == []
    assert _unlisted(["checks/data/new.csv", "tools/new.tif"], page) == ["checks/data/new.csv", "tools/new.tif"]
