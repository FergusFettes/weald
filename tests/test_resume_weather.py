import subprocess
import sys

import numpy as np
import pytest

PROG = r'''
import sys, numpy as np
from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround
g = SyntheticGround.landform("flat", n=4, cell_m=250., t_sea=4., t_sd=2., p_cv=.2, seed=42)
mk = lambda: runner("bins", g, climate="yearly", seed_rain=1., disturbance="none")
what, path = sys.argv[1], sys.argv[2]
if what == "whole":
    np.save(path, np.asarray(mk().run(range(40), seed=5)[1])[20:])
elif what == "first":
    r = mk(); st = r.run(range(20), seed=5)[0]; r.save(st, path)
elif what == "second":
    r = mk(); st = r.load(path); np.save(path + ".out.npy", np.asarray(r.run(range(20, 40), seed=5, state=st)[1]))
'''


def _go(*a):
    subprocess.run([sys.executable, "-c", PROG, *a], check=True, capture_output=True, timeout=600)


def test_a_yearly_run_cut_and_taken_up_in_a_new_process_equals_the_unbroken_one(tmp_path):
    whole, cut = str(tmp_path / "whole.npy"), str(tmp_path / "cut.npz")
    _go("whole", whole)
    _go("first", cut)
    _go("second", cut)
    np.testing.assert_array_equal(np.load(cut + ".out.npy"), np.load(whole))


def test_yearly_checkpoints_carry_the_means_and_old_states_are_refused(tmp_path):
    from weald.bench.common import runner
    from weald.ground.synthetic import SyntheticGround
    from weald.run.runner import save
    g = SyntheticGround.landform("flat", n=4, cell_m=250., t_sea=4., t_sd=2., p_cv=.2, seed=42)
    r = runner("bins", g, climate="yearly", seed_rain=1., disturbance="none")
    st = r.run(range(2), seed=5, checkpoint=tmp_path)[0]
    again = runner("bins", g, climate="yearly", seed_rain=1., disturbance="none")
    again.load(tmp_path / "state_2.npz")
    assert r.hist()
    np.testing.assert_equal(again.hist(), r.hist())
    save(st, tmp_path / "old.npz", r._geometry())
    with pytest.raises(ValueError, match="running means"):
        r.load(tmp_path / "old.npz")
