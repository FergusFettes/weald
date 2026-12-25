import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_die_fit_stops_without_a_named_entry():
    env = {k: v for k, v in os.environ.items() if k != "ENTRY"}
    p = subprocess.run([sys.executable, str(ROOT / "bench_box/die_fit.py"), "oak", "1"], env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode != 0 and "name the entry" in p.stderr


def test_stand_benches_stop_without_a_named_entry():
    env = {k: v for k, v in os.environ.items() if k != "ENTRY"}
    for b in ("closed_yearly.py", "crown_storm.py"):
        p = subprocess.run([sys.executable, str(ROOT / "bench_box" / b), "oak", "1"], env=env, capture_output=True, text=True, timeout=300)
        assert p.returncode != 0 and "name the entry" in p.stderr, b


def test_a_runner_says_where_each_kind_s_young_come_from(capsys):
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.taxa.library import load
    r = runner("individuals", SyntheticGround.sites([{}], patches=1), lib=load("british15").subset(["oak", "birch"]),
               establishment="counted_young", young_oak="by_seeds", young_m2=(("birch", 0.38),), crowns="crowded")
    line = capsys.readouterr().err
    assert r.settings in line and "oak=0.065(young_oak:by_seeds)" in line and "birch=0.38(young_m2)" in line and "crowns=crowded" in line
