"""Building #1/#9. Dead in three years by shade, young ash, beech and oak, under each arm of young_shade_death.yaml.

uv run python experiments/young_shade_sums.py        (no runs: the rules' own sums, on the lowland bench's params)
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import oak_first as O

from weald.processes import rates

HS = (0.8, 1.3, 2.0, 4.0, 6.0)
LS = (0.02, 0.05, 0.10, 0.15, 0.20)
KINDS = ("ash", "beech", "oak")


def arms(kind, L):
    """Yearly shade hazard under each arm, before young_weight."""
    c, a, s, _ = (v[0] for v in rates.young_death_measured([kind], "high"))
    cl, al, sl, _ = (v[0] for v in rates.young_death_measured([kind], "low"))
    return {"measured_high": c + a * math.exp(-(L - rates.SHADE_L5) / s),
            "measured_low": cl + al * math.exp(-(L - rates.SHADE_L5) / sl),
            "no floor": a * math.exp(-(L - rates.SHADE_L5) / s)}


def main():
    r = O.make("lowland", "middle", 1)
    p = {k: np.asarray(v) for k, v in r.params.items()}
    names = list(r.lib.names)
    print("Dead in 3 years by the shade rule, %, the model's young_weight applied. arm1 preset (p0 0.05, m 10), arm2 (0.30, 10),")
    print("arm3 as measured (ash and beech high Petritan, beech low and oak Kunstler). 'no floor': oak's curve without its open-wood 5 %/yr.")
    print(f"{'kind':6s}{'h':>5s}{'dbh':>6s}{'fade':>6s}{'l0':>8s}  " + "".join(f"{int(L*100):>5d}%" for L in LS))
    for k in KINDS:
        i = names.index(k)
        pe = {key: v[i] if np.ndim(v) else v for key, v in p.items()}
        for h in HS:
            d = float(rates.stem_dbh(h, pe))
            w = float(rates.young_weight(d))
            l0 = float(rates.young_l0_at(h, pe["yl0"], pe["yl1"], pe["yl2"]))
            rows = {}
            for name, p0, mm in (("arm1", 0.05, 10.0), ("arm2", 0.30, 10.0)):
                rows[name] = [-math.log1p(-float(rates.young_shade_p(L, l0, p0, mm))) for L in LS]
            for name in ("measured_high", "measured_low", "no floor"):
                rows[name] = [arms(k, L)[name] for L in LS]
            for name, hz in rows.items():
                if k != "beech" and name == "measured_low":
                    continue
                if k != "oak" and name == "no floor":
                    continue
                head = f"{k:6s}{h:>5}{d:>6.2f}{w:>6.2f}{l0:>8.4f}  " if name == "arm1" else " " * 31
                print(head + "".join(f"{100 * (1 - math.exp(-3 * x * w)):>5.0f}" for x in hz) + f"  {name}")
        print()
    print("Petritan 2007 p. 405, 3 years: beech 32 / 3, ash 40 / 8, sycamore 57 / 13 % at 5 / 10 % light.")
    print("Kunstler 2005, counted, a year: downy oak 16 / 13 / 9 / 6 / 5 % at 5 / 10 / 20 / 50 / 100 %; beech 2 % at 5, 1-2 above.")


if __name__ == "__main__":
    main()
