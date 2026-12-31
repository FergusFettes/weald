"""Building #11. What wold's ground of today gives riverside trees on the five boxes: water by month, flood days, climate, season length. No tree is grown.

WOLD_RAW_PATH set; uv run --with-editable WOLD python experiments/flood_range_ground.py STORE LINES OUT.npz SITE"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
MID = np.array([15.5, 45, 74.5, 105, 135.5, 166, 196.5, 227.5, 258, 288.5, 319, 349.5])
YEARS = 40


def season(tas, over):
    """Days a year whose mean, drawn straight between mid-months, is over `over` C; and how many fall in April to September. tas (..., 12)."""
    day = np.arange(365) + 0.5
    x = np.concatenate([[MID[-1] - 365], MID, [MID[0] + 365]])
    t = np.asarray(tas, float).reshape(-1, 12)
    warm = np.array([np.interp(day, x, np.concatenate([[r[-1]], r, [r[0]]])) > over for r in t])
    return warm.sum(1).reshape(np.shape(tas)[:-1])


def main():
    import sun_boxes
    import wold

    store, lines, out, site = sys.argv[1:]
    a = SimpleNamespace(site=site, store=store, lines=lines, peat=None, years=YEARS, seed=1, arm="sun", bog_water="on")
    g, mg, _ = sun_boxes.ground(a)
    fs = [g.forcing(range(y, y + sun_boxes.BLOCK)) for y in range(0, YEARS, sun_boxes.BLOCK)]
    keep = {k: np.concatenate([np.asarray(f[k], float) for f in fs]) for k in ("water_depth", "tas", "pr", "flood_days")}
    names = [c.name for c in mg.classes]
    frac = np.asarray(fs[-1]["site_fraction"], float)[-1]
    got = {"wold": wold.__file__, "names": names}
    r, c = mg.at
    tas = keep["tas"].mean(0)[r, c]
    for z in ("riverbank", "floodplain"):
        j = names.index(z)
        fd = keep["flood_days"][:, r, c, j]
        got[z] = {"ha": round(float(frac[r, c, j].sum() * 100), 1), "flood_days_min_max_over_squares_and_years": [float(fd.min()), float(fd.max())]}
    got["season_days"] = {str(t): [int(v) for v in np.percentile(season(tas, t), [0, 50, 100])] for t in (5, 10)}
    got["tas"] = [round(float(v), 1) for v in tas.mean(0)]
    np.savez_compressed(out, meta=json.dumps(got), depth=keep["water_depth"][10:].mean(0)[r, c][:, [names.index("riverbank"), names.index("floodplain")]],
                        frac=frac[r, c][:, [names.index("riverbank"), names.index("floodplain")]], tas=tas, pr=keep["pr"].mean(0)[r, c],
                        base=np.broadcast_to(np.asarray(fs[-1]["base_status"], float)[-1], frac.shape)[r, c][:, [names.index("riverbank"), names.index("floodplain")]])
    print(site, json.dumps(got), flush=True)


if __name__ == "__main__":
    main()
