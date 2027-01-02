"""Building #9. Does uneven light inside a stand (Config.light_spots) bring oak back? (light_spots.yaml)

uv run python experiments/light_spots.py run WOOD ARM SEED [YEARS]     one wood, a file into $OAK_OUT
uv run python experiments/light_spots.py steps DIR                     oak, ash and beech reaching 7, 15 and 30 cm, CSV
uv run python experiments/light_spots.py table DIR                     one row a run, CSV on stdout

WOOD: lakes | nobeech | lowland (oak_first.py's). ARM: a storm rule (gales | edge | gaps), then the light: even | s02 | s05 |
s05_moving (every tree changes its spot each year, so only entry sees them). gales_s05 and so on. Middle counts, today's oak;
_many at the end gives oak the top of its own count, 0.015 a m2 of crown a year, and leaves the rest at the middle;
_ten gives it ten times its middle, 0.046, past any count.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import oak_first as bench

STORMS = {"gales": {}, "edge": {"storm_rule": "gales_edge"}, "gaps": bench.GAPS}
LIGHT = {"even": {}, "s02": {"light_spots": 0.02}, "s05": {"light_spots": 0.05}, "s05_moving": {"light_spots": 0.05, "light_spots_keep": 0.0}}
ARMS = {f"{a}_{b}": {"young_end": "middle", "disperse_method": "fft"} | x | y for a, x in STORMS.items() for b, y in LIGHT.items()}
ARMS |= {f"{k}_{n}": v | {"young_m2": (("oak", m),)} for k, v in ARMS.items() for n, m in (("many", 0.015), ("ten", 0.046))}
WATCH = ("oak", "ash", "beech", "birch", "elm", "lime", "holly", "hazel")


def table(folder):
    out = csv.writer(sys.stdout)
    out.writerow(["wood", "arm", "seed", "floor_300_600", "trunk_300", "trunk_600", "stems7_600", "young_600", "oak_trunk_300", "oak_trunk_600",
                  "oak_stems7_600", "oak_door", "ash_door", "beech_door", "oak_recruits", "oak_past7", "ash_past7", "beech_past7",
                  "oak_lost7", "ash_lost7", "beech_lost7", *(f"{k}_600" for k in WATCH)])
    for p in sorted(Path(folder).glob("*.npz")):
        z = np.load(p)
        wood, arm, seed = p.stem.split("-")
        names, late = list(z["names"]), slice(300, 600)

        def at(key, year, z=z):  # mean of the ten years up to it, a hectare, by kind
            return z[key][year - 10:year].mean(0)

        def of(v, k, names=names):
            return float(v[names.index(k)]) if k in names else float("nan")
        flow = {k: z[k][late].sum(0) for k in ("offered", "past_light", "past_1_3m", "past_7cm")}
        door = flow["past_light"] / np.maximum(flow["offered"], 1e-12)
        t3, t6 = at("trunk", 300), at("trunk", 600)
        lost = flow["past_7cm"] + z["stems_7cm"][299] - z["stems_7cm"][599]  # stems over 7 cm gone, years 300-600
        row = [z["floor"][late].mean() * 100, t3.sum(), t6.sum(), at("stems_7cm", 600).sum(), at("young", 600).sum(), of(t3, "oak"), of(t6, "oak"),
               of(at("stems_7cm", 600), "oak"), *(100 * of(door, k) for k in ("oak", "ash", "beech")), of(flow["past_1_3m"], "oak"),
               *(of(flow["past_7cm"], k) for k in ("oak", "ash", "beech")),
               *(of(lost, k) for k in ("oak", "ash", "beech")), *(100 * of(t6, k) / t6.sum() for k in WATCH)]
        out.writerow([wood, arm, seed, *(f"{v:.4g}" for v in row)])


def steps(folder):
    """Stems a hectare reaching each size in years 300-600, and the crown they came from."""
    out = csv.writer(sys.stdout)
    out.writerow(["wood", "arm", "seed", "kind", "crown_m2", "past_1.3m", "past_7cm", "past_15cm", "past_30cm", "over15_300", "over15_600"])
    for p in sorted(Path(folder).glob("*.npz")):
        z = np.load(p)
        for k in ("oak", "ash", "beech"):
            if k in z["names"]:
                i = list(z["names"]).index(k)
                row = [z["crown"][300:600, i].mean(), *(z[c][300:600, i].sum() for c in ("past_1_3m", "past_7cm", "past_15cm", "past_30cm")),
                       z["grown_15cm"][299, i], z["grown_15cm"][599, i]]
                out.writerow([*p.stem.split("-"), k, *(f"{v:.4g}" for v in row)])


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"] and len(sys.argv) in (5, 6):
        bench.OLD_OAK, bench.SLOTS = False, 2048
        bench.ARMS |= ARMS
        bench.run(sys.argv[2], sys.argv[3], int(sys.argv[4]), *map(int, sys.argv[5:]))
    elif sys.argv[1:2] == ["table"] and len(sys.argv) == 3:
        table(sys.argv[2])
    elif sys.argv[1:2] == ["steps"] and len(sys.argv) == 3:
        steps(sys.argv[2])
    else:
        sys.exit(__doc__)
