"""Building, #82. Run with uv run python experiments/forclim_season.py."""

from unittest.mock import patch

import numpy as np

from weald.ground.synthetic import monthly_tas
from weald.processes import water


def compare(mean, rain, amplitude):
    tas = np.tile(monthly_tas(np.array(mean), amplitude[:, None, None, None]), (2, 1))
    pr = np.broadcast_to(rain[:, None, None, None] / 12, (rain.size, 1, 2, 12))
    capacity = water.AWC_PER_M * np.arange(1, 151) / 100
    args = pr, water.thornthwaite(tas, 52), tas, capacity
    bucket = water.forclim_bucket
    base = bucket(*args)
    # Change the counting mask alone. Thaw also uses TM_DTT, so freeze
    # the melt potential at the original temperatures and threshold.
    melt = water.thaw(tas, 0.0, "forclim", np)
    months = (melt[..., y, m] for y in range(2) for m in range(12))
    with patch.object(water, "thaw", side_effect=months), patch.object(water, "TM_DTT", -np.inf):
        annual = bucket(*args, stabilize=True)
    for name, index in [
        ("monthly", base),
        ("stable", bucket(*args, stabilize=True)),
        ("annual", annual),
        ("full access", bucket(*args, full_access=True)),
    ]:
        print(mean, name, (np.diff(index) < -1e-14).sum(),
              abs(index[..., 79:] - base[..., 79:]).max())
        if mean == 5:
            print("190 mm, 10 C amplitude, 80 and 81 cm", index[10, 9, 79:81])
        if rain[0] == 600:
            print("wet minimum from 1500 mm, largest change", index[:, 9:].min(),
                  abs(index - base).max())
        elif mean == 10:
            print("240 mm, 7 C amplitude, 10 and 80 cm", index[7, 14, [9, 79]])


if __name__ == "__main__":
    for mean in (5., 8., 10.):
        compare(mean, np.arange(100, 401, 10), np.arange(11))
    compare(10., np.arange(600, 2001, 100), np.array([6.5]))
