import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_die_fit_stops_without_a_named_entry():
    env = {k: v for k, v in os.environ.items() if k != "ENTRY"}
    p = subprocess.run([sys.executable, str(ROOT / "bench_box/die_fit.py"), "oak", "1"], env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode != 0 and "name the entry" in p.stderr
