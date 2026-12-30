"""Synthetic depth sweep for #82. Run with uv run python experiments/forclim_steps.py."""

import numpy as np

from weald.ground.synthetic import monthly_tas
from weald.processes import water


def sweep(rain, amplitude, steps, stabilize, mean=10.0):
    tas = np.tile(monthly_tas(np.array(mean), amplitude[:, None, None, None]), (2, 1))
    pr = np.broadcast_to(rain[:, None, None, None] / 12, (rain.size, 1, 2, 12))
    capacity = water.AWC_PER_M * np.arange(1, 151) / 100
    return water.forclim_bucket(
        pr, water.thornthwaite(tas, 52), tas, capacity, steps=steps, stabilize=stabilize
    )


if __name__ == "__main__":
    for steps, stabilize in [(1, False), (4, False), (12, False), (1, True)]:
        dry = sweep(np.arange(100, 401, 10), np.arange(11), steps, stabilize)
        wet = sweep(np.arange(600, 2001, 100), np.array([6.5]), steps, stabilize)[0]
        diff = np.diff(dry, axis=-1)
        print(
            steps,
            stabilize,
            (diff < -1e-14).sum(),
            diff.min(),
            dry[7, 14, [9, 39, 79, 149]],
        )
        if steps == 1 and not stabilize:
            base = dry
            control = wet
        print(abs(dry[..., 79:] - base[..., 79:]).max(), wet[9:].min(), wet[9:].max())
        print(np.round(np.c_[wet[:, 9], wet[:, 79], abs(wet - control).max(axis=1)], 5))

    for mean in (5.0, 8.0):
        cold = sweep(np.arange(100, 401, 10), np.arange(11), 1, True, mean)
        delta = np.diff(cold, axis=-1)
        amp, row, col = np.unravel_index(delta.argmin(), delta.shape)
        print(
            "Mean C, losses below 80 cm, total losses, worst amplitude, rain, depth cm, ratios"
        )
        print(
            mean,
            (delta[..., :79] < -1e-14).sum(),
            (delta < -1e-14).sum(),
            amp,
            100 + 10 * row,
            col + 1,
            cold[amp, row, col : col + 2],
        )
        deep = delta[..., 79:]
        amp, row, col = np.unravel_index(deep.argmin(), deep.shape)
        print(
            "Worst deep pair",
            amp,
            100 + 10 * row,
            col + 80,
            cold[amp, row, col + 79 : col + 81],
        )
