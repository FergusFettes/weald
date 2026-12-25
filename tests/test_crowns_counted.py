import csv
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from weald.bench.common import runner
from weald.ground.synthetic import SyntheticGround
from weald.processes import rates
from weald.taxa.library import load

KINDS = ["birch", "pine", "hazel", "oak", "elm", "alder", "lime", "ash", "beech", "willow", "aspen", "yew"]
CSV = Path.home() / "orchestrator/tree-lib/reports/canopy-crown-at-dbh.csv"


def test_lines_stand_on_the_counted_points():
    rows = {r["species"]: r for r in csv.DictReader(open(CSV)) if r["source"].startswith("Tallo-Europe")}
    assert rows, "the clean table has no Tallo-Europe rows" if CSV.exists() else None
    if rows is None:
        pytest.skip("no csv")
    q = rates.crown_counted_params(KINDS, "counted")
    for kind, sp, ds in (("beech", "Fagus sylvatica", (10, 20, 30, 60)), ("pine", "Pinus sylvestris", (10, 20, 30, 40)),
                         ("ash", "Fraxinus excelsior", (20, 30, 40)), ("birch", "Betula pendula", (10, 20, 30, 40)),
                         ("lime", "Tilia platyphyllos", (20, 30, 40))):
        i = KINDS.index(kind)
        for d in ds:
            ours = float(np.exp(q["ca_a"][i]) * d ** q["ca_b"][i])
            assert ours == pytest.approx(float(rows[sp][f"cpa_m2_dbh{d}"]), rel=0.03), (kind, d)


def test_hazel_by_its_stool_crowded_cuts_the_rest_and_small_trees_go_at_today_s_power():
    i = KINDS.index("hazel")
    d = 10.0
    q = rates.crown_counted_params(KINDS, "crowded")
    assert float(np.exp(q["ca_a"][i]) * d ** q["ca_b"][i]) == pytest.approx(np.pi / 4 * 100 / 19) and q["ca_scale"][i] == 1.0
    e, a = KINDS.index("elm"), KINDS.index("ash")
    li = KINDS.index("lime")
    q2 = rates.crown_counted_params(KINDS, "counted", elm="lime", ash="hemery")
    assert (q2["ca_a"][e], q2["ca_b"][e]) == (q["ca_a"][li], q["ca_b"][li]) and q2["ca_a"][a] == rates.CROWN_ASH_HEMERY[0]
    assert q["ca_scale"][KINDS.index("beech")] == 0.45 and q["ca_on"][KINDS.index("willow")] == 0.0


def test_off_is_today_to_the_bit_and_on_moves_no_light():
    g = SyntheticGround.sites([{}], patches=1)
    lib = load("british15").subset(KINDS)
    runs = {c: runner("individuals", g, lib=lib, slots=256, patch_m2=900.0, seed_rain=0.0) if c == "off" else
            runner("individuals", g, lib=lib, slots=256, patch_m2=900.0, seed_rain=0.0, crowns=c) for c in ("off", "today", "counted")}
    out = {}
    for c, r in runs.items():
        st = r.init_state(0)
        st, _ = r.plant(st, "beech", np.full(st["frac"].shape, 20.0), 1.3, seed=1, year=0)
        st, _ = r.plant(st, "hazel", np.full(st["frac"].shape, 20.0), 1.3, seed=2, year=0)
        st, raw, _ = r.run(range(0, 20), state=st, seed=1)
        out[c] = (np.asarray(st["h"]), np.asarray(raw))
    assert np.array_equal(out["off"][0], out["today"][0]) and np.array_equal(out["off"][1], out["today"][1])
    from weald.core.model import RAW
    assert not np.array_equal(out["off"][1][..., RAW.index("ca")], out["counted"][1][..., RAW.index("ca")])


def test_crown_area_follows_the_line_and_carries_down_at_one_and_a_half():
    q = {k: jnp.asarray(v) for k, v in rates.crown_counted_params(["elm"], "counted").items()}
    a, b, lo = float(q["ca_a"][0]), float(q["ca_b"][0]), float(q["ca_lo"][0])
    p = q | {"ca_coef": jnp.ones(1)}
    import unittest.mock as um
    for d in (2.0, lo, 20.0, 50.0):
        with um.patch.object(rates, "stem_dbh", lambda h, p: h):
            got = float(rates.crown_area(jnp.asarray([d]), p)[0])
        want = np.exp(a) * max(d, lo) ** b * min(d / lo, 1.0) ** 1.5
        assert got == pytest.approx(want, rel=1e-6)
    with pytest.raises(ValueError, match="crowns"):
        runner("individuals", SyntheticGround.sites([{}], patches=1), lib=load("british15").subset(["elm"]), crowns="counted", canopy="weald")
