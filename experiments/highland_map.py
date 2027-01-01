"""Building #2. Batch independent whole woods with their own depths and gusts."""

import csv
import os
import sys
import time
from itertools import product
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
from highland_pine import one

from weald.core.model import RAW
from weald.processes import rates

STARTS = list(product((2, 4), (1, 4)))
SEEDS = (1, 2, 3)
STEP = 50
FIELDS = "count,entry,growth,cm,birch_cells,rowan_cells,seed,year,pine,birch,rowan,stems,area,peak".split(
    ","
)


def setup(arm, end, seed, sources):
    return one(arm, end, seed, sources=sources, audit=lambda r, st, *_: (r, st))


def batch(r, states, cases, stop, writer, labels, trial):
    # Runner.run_batch shares forcing. Map the same scan over forcing too.
    seeds = np.array([s for cm, b, row, s in cases], np.uint32)
    state = jax.tree.map(
        lambda *xs: jnp.stack(xs), *(states[b, row, s] for cm, b, row, s in cases)
    )
    r.model.check_params(r.params)
    if r.cfg.dtype != "float64" or r.frames or r.hold:
        raise ValueError("need annual double precision")

    def grow(st, f, years, seed):
        st, (raw, _) = r._scan_impl(st, f, years, r.params, seed, r.gcell)
        stands = raw.reshape(STEP, 16, r.model.T, len(RAW))
        n = stands[..., RAW.index("stems")]
        area = stands[..., RAW.index("ba")]
        return st, (
            n.sum(-1).max() * r.cfg.patch_m2 / 10000,
            n[-1].sum() / 16,
            area[-1].mean(0),
            jnp.isfinite(n + area).all(),
        )

    scan = jax.jit(jax.vmap(grow, in_axes=(0, 0, None, 0)))
    with np.load(os.environ["GUSTS"]) as z:
        gust = {s: z[f"gust_9_{s}"] for s in SEEDS}
    peak = np.zeros(len(cases))
    elapsed = 0
    for start in range(0, stop, STEP):
        years = range(start, start + STEP)
        fields = r.forcing(years)
        if not start:
            r._check_edits(r.params, {k: v[:1] for k, v in fields.items()})
        f = {
            k: np.broadcast_to(v, (len(cases), *v.shape)).copy()
            for k, v in fields.items()
        }
        for i, (cm, _b, _row, s) in enumerate(cases):
            f["gust"][i] = gust[s][np.arange(start, start + STEP) % len(gust[s])][
                :, None, None, None
            ]
            if cm != "dry":
                f["water_depth"][i] = cm / 100
        args = jax.block_until_ready(jax.device_put((state, f, np.array(years), seeds)))
        if trial and not start:
            jax.block_until_ready(scan(*args))
        t = time.monotonic()
        state, values = jax.block_until_ready(scan(*args))
        elapsed += time.monotonic() - t
        used, stems, area, finite = map(np.asarray, values)
        peak = np.maximum(peak, used.round())
        if not finite.all() or (area < 0).any():
            raise ValueError((labels, years, peak, area))
        if not start and labels[0] == "high" and stop == 1000:
            print(labels, "first 50 years", elapsed, "peak", peak.max(),
                  "memory", jax.devices()[0].memory_stats(), flush=True)
        if years.stop in (400, stop):
            for case, n, a, k in zip(cases, stems, area, peak):
                pct = (
                    [
                        100 * a[r.lib.names.index(kind)] / a.sum()
                        for kind in ("pine", "birch", "rowan")
                    ]
                    if a.sum()
                    else [np.nan] * 3
                )
                if a.sum():
                    np.testing.assert_allclose(sum(pct), 100)
                writer.writerow(
                    [
                        *labels,
                        *case,
                        years.stop,
                        *np.round([*pct, n, a.sum()], 6),
                        int(k),
                    ]
                )
    print(
        labels,
        len(cases) * 16,
        stop,
        elapsed,
        len(cases) * 16 * stop / elapsed,
        "peak",
        peak.max(),
        "memory",
        jax.devices()[0].memory_stats(),
        flush=True,
    )


def onset_batch(end, trial, writer, *, small=False):
    """Repeat the sown comparison inside the fitted rise, with both trial fits."""
    from highland_onset import INTERIOR, onsets
    from sown_pine import ramp

    states = {}
    starts = [(2, 1)] if small else STARTS
    for (b, row), seed in product(starts, SEEDS):
        runner, states[b, row, seed] = setup("whole+bog+sown_pine", end, seed, (b, row))
    cases = list(product(INTERIOR, (2, 4), (1, 4), SEEDS))
    if small:
        cases = [(20, 2, 1, seed) for seed in SEEDS]
    elif trial:
        cases = cases[:24]
    for cm in onsets():
        # Each batch traces its own scan while the experimental curve is in scope.
        with patch.dict(rates.SEEDLING_WET, pine_sown=ramp(cm)):
            batch(runner, states, cases, STEP if trial else 1000, writer,
                  (end, "hard", f"sown_pine_{cm}"), trial and not small)
    if not trial:
        for arm, label in [("whole+bog", "preset"), ("whole+bog+birchonly", "birch")]:
            runner, check = setup(arm, end, 1, (2, 1))
            jax.tree.map(np.testing.assert_array_equal, states[2, 1, 1], check)
            batch(runner, states, cases, 1000, writer, (end, "hard", label), False)


def peat_batch(end, trial, writer):
    """Compare poor_peat_entry (birch 0.5 vs 1.0) and seedling_wet='birch' at wet_slope_guess 0.1 and 0.3 on real peat (base_status=0.1)."""
    depths = (5, 17) if trial else (5, 10, 17, 25, 35)
    arms = [
        ("wg01_ppe05", "preset", "whole+bog+peat+wg01"),
        ("wg01_ppe10", "preset", "whole+bog+peat+wg01+unhalved"),
        ("wg01_ppe05", "birch", "whole+bog+peat+wg01+birchonly"),
        ("wg01_ppe10", "birch", "whole+bog+peat+wg01+unhalved+birchonly"),
        ("wg03_ppe05", "preset", "whole+bog+peat+wg03"),
        ("wg03_ppe10", "preset", "whole+bog+peat+wg03+unhalved"),
        ("wg03_ppe05", "birch", "whole+bog+peat+wg03+birchonly"),
        ("wg03_ppe10", "birch", "whole+bog+peat+wg03+unhalved+birchonly"),
    ]
    if trial:
        arms = [arms[0], arms[1], arms[4], arms[5]]
    states = {}
    for (b, row), seed in product(STARTS, SEEDS):
        _, states[b, row, seed] = setup(arms[0][2], end, seed, (b, row))
    cases = list(product(depths, (2, 4), (1, 4), SEEDS))
    for entry, growth, arm in arms:
        runner, check = setup(arm, end, 1, (2, 1))
        jax.tree.map(np.testing.assert_array_equal, states[2, 1, 1], check)
        for i in range(0, len(cases), 30):
            batch(runner, states, cases[i : i + 30], STEP if trial else 1000, writer, (end, entry, growth), trial)


def run(mode):
    if mode not in ("peat_trial", "peat_cpu", "peat_low", "peat_high", "onset", "onset_high", "onset_small_cpu", "onset_trial", "onset_cpu", "sown", "sown_trial", "sown_cpu", "map", "trial", "cpu", "pine", "birch", "birch_trial", "birch_cpu", "entry", "entry_trial"):
        raise ValueError(mode)
    print(jax.devices(), flush=True)
    if not mode.endswith("cpu") and "cuda" not in str(jax.devices()).lower():
        raise RuntimeError("expected CUDA")
    trial = mode.endswith(("trial", "cpu"))
    with (Path(os.environ["SWARM_JOB_SUMMARY"]) / f"{mode}.csv").open("w") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(FIELDS)
        if mode.startswith("peat"):
            end = "high" if mode == "peat_high" else "low"
            peat_batch(end, trial, writer)
            return
        if mode == "onset_high":
            onset_batch("high", False, writer)
            return
        if mode.startswith("onset"):
            for end in (("low",) if trial else ("low", "high")):
                onset_batch(end, trial, writer, small=mode == "onset_small_cpu")
            return
        rules = list(product(("hard", "shared"), ("preset", "paired"))) + [
            ("dry", "dry")
        ]
        if mode in ("birch", "birch_trial", "birch_cpu"):
            rules = [("hard", "birch"), ("hard", "preset")]
        if mode.startswith("entry"):
            rules = [("planted", "paired"), ("hard", "paired")]
        if mode.startswith("sown"):
            rules = list(product(("hard", "shared"), ("sown_pine", "sown")))
            rules.append(("hard", "preset"))
        if mode == "pine":
            rules = [("hard", "pine")]
        for end in ("low", "high"):
            for entry, growth in rules:
                arm = "whole" if entry == "dry" else "whole+bog"
                arm += "+planted" if entry == "planted" else ""
                arm += "+shared" if entry == "shared" else ""
                arm += "+birchpaired" if growth == "paired" else ""
                arm += "+pineleaders" if growth == "pine" else ""
                arm += "+birchonly" if growth == "birch" else ""
                if growth in ("sown", "sown_pine"):
                    arm += "+" + growth
                if entry == "dry" or (entry, growth) == rules[0]:
                    starts = {}
                    for (b, row), s in product(STARTS, SEEDS):
                        r, starts[b, row, s] = setup(arm, end, s, (b, row))
                else:
                    # Entry and seedling rules cannot affect planted adults.
                    r, check = setup(arm, end, 1, (2, 1))
                    jax.tree.map(np.testing.assert_array_equal, starts[2, 1, 1], check)
                depths = (
                    ["dry"]
                    if entry == "dry"
                    else [5, 2, 4]
                    if entry == "shared"
                    else [5, 2, 4, 10, 35]
                )
                if mode in ("birch", "sown") and growth == "preset":
                    depths = [5]  # check the archived controls after #74
                if mode.startswith("entry"):
                    depths = [5, 3, 7, 10, 35]
                cases = list(product(depths, (2, 4), (1, 4), SEEDS))
                batch(
                    r,
                    starts,
                    cases[:24] if trial else cases,
                    50 if trial else (400 if mode == "entry" else 1000),
                    writer,
                    (end, entry, growth),
                    trial,
                )
                out.flush()
                if trial and (mode != "entry_trial" or entry == "hard"):
                    return


if __name__ == "__main__":
    run(sys.argv[1])
