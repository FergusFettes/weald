"""Score the two stages in forclim_default.yaml. Pass Britain and reserve grow JSON files in order."""

import json
import sys
from pathlib import Path

import numpy as np
from forclim_draw_coupled import SEEDS  # also puts checks on the path

from weald.ground.synthetic import SyntheticGround


def british(grid):
    site = {"t_mean": 10., "precip": 850., "soil_depth": 0.1}
    old, new = [SyntheticGround.sites([site], forclim_draw=rule).forcing(range(1))["aet_pet_tm"][0, 0, 0, 1]
                for rule in ("forclim", "stabilize")]
    print("AET/PET", old, new)
    assert new - old > 0.15
    depth = np.array([s["soil_depth"] for s in grid["sites"]])
    rain = np.array([s["precip"] for s in grid["sites"]])
    assert grid["seeds"] == list(SEEDS) and len(depth) == 35
    shallow = depth < 0.8
    for key in ("aet_pet_tm", "ba", "stems", "shares"):
        old, new = [np.asarray(grid["arms"][rule][key]) for rule in ("forclim", "stabilize")]
        assert np.isfinite([old, new]).all()
        delta = new - old
        if key == "aet_pet_tm":
            np.testing.assert_array_equal(old[~shallow], new[~shallow])
            continue
        np.testing.assert_array_equal(old[:, ~shallow], new[:, ~shallow])
        print(key, "shallow", old[:, shallow].mean(1), delta[:, shallow].mean(1))
        for r, d, diff in zip(rain, depth, delta.swapaxes(0, 1), strict=True):
            print(key, r, d, diff)
        if key == "ba":
            target = (rain == 850) & (depth == 0.1)
            print("850 mm 0.1 m", old[:, target].ravel(), delta[:, target].ravel())
            assert target.sum() == 1 and (delta[:, target] >= 20).all()
            assert (delta[:, shallow].mean(1) > 0).all()
    print(grid["taxa"])


def measures(n, d, area):
    from c2_6_sdi import sdi

    return [n, d, sdi(n, d), area]


def reserves(results):
    plots = {(p["reserve"], p["plot"]): p for p in results["plots"]}
    keys = sorted(plots)
    assert len(keys) == 20
    obs = np.array([measures(plots[k]["obs_stems"], plots[k]["obs_dq"], plots[k]["obs_ba"]) for k in keys])
    rows = {(r["rule"], r["seed"], r["reserve"], r["plot"]): r for r in results["rows"]}
    peak = max(r["sampled_max_slots"] for r in rows.values())
    print("sampled slots", peak)
    assert peak < 3072
    print("constant", np.median(abs(np.log(np.median(obs, axis=0) / obs)), axis=0))
    arms = []
    shares = []
    for rule in ("forclim", "stabilize", "full_access"):
        pairs = [[rows[rule, seed, *k] for k in keys] for seed in SEEDS]
        w = np.array([[measures(r["stems"], r["dq"], r["ba_total"]) for r in pair] for pair in pairs])
        assert np.isfinite(w).all()
        arms.append(w)
        shares.append([[np.array(r["ba_by_taxon"]) / max(r["ba_total"], 1e-9) for r in pair] for pair in pairs])
        print(rule, "mean", w.mean(1), "errors", np.median(abs(np.log(np.maximum(w, 1e-9) / obs)), axis=1))
    delta = arms[1] - arms[0]
    for i, key in enumerate(keys):
        ds = np.array([shares[1][j][i] - shares[0][j][i] for j in range(len(SEEDS))])
        assert np.isfinite(ds).all()
        print(*key, delta[:, i, 3], delta[:, i, 0], plots[key]["taxa"], ds.mean(0) * 100)
    errors = abs(np.log(np.maximum(arms[:2], 1e-9) / obs))

    def paired(mask):
        before, after = np.median(errors[:, :, mask, :], axis=2)
        return after - before

    change = paired(slice(None))
    print("paired", change, "mean", change.mean(0), "mean physical change", delta.mean(1))
    names = np.array([k[0] for k in keys])
    omitted = np.array([paired(names != name).mean(0) for name in np.unique(names)])
    print("leave one out", omitted.min(0), omitted.max(0))
    assert (change.mean(0) <= np.log(1.05)).all()


if __name__ == "__main__":
    np.set_printoptions(precision=5, suppress=True, linewidth=150)
    british(json.loads(Path(sys.argv[1]).read_text())["britain_bins"])
    reserves(json.loads(Path(sys.argv[2]).read_text())["reserves_boxes_03m"])
