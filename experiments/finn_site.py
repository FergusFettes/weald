"""Hand sum. What class of ground the Finnish pine trials stand on, from height at two ages against Booklet 34's pine top heights,
and what Grzeszkiewicz's site rule (light use times exp(0.085 or 0.040) a metre of top height at 100 years, mean 24.4) makes of it.
Then on Gustavsen 1980's curve for pine in south Finland (Folia Forestalia 454 p. 14, librarian), and the wood the control plots
would have made had they climbed at their class's pace. Trials: Saarinen 2022 Tables 1 and 2, controls; ages 50, 45, 59 at the start."""
import csv
from collections import defaultdict
from math import exp

import numpy as np

T = defaultdict(dict)
for r in csv.DictReader(open("checks/data/bk34_main_crop.csv")):
    if r["species"] == "SP":
        T[int(r["yield_class"])][int(r["age"])] = float(r["top_height_m"])
classes = sorted(T)


def at(c, age):
    return float(np.interp(age, sorted(T[c]), [T[c][a] for a in sorted(T[c])]))


def place(h, age):
    hs = [at(c, age) for c in classes]
    c = float(np.interp(h, hs, classes))
    return c, float(np.interp(c, classes, [at(k, 100) for k in classes])), hs[0] <= h <= hs[-1]


AGE, SPAN = (50 + 45 + 59) / 3, 37 / 3  # the trials ran 13, 12 and 12 years
# top height, the 100 thickest a hectare: at least the mean weighted by trunk area; at most the mean tree plus 1.9 spreads times 0.8,
# height and thickness taken to go together at 0.8 (a guess)
for label, heights in {"weighted mean (low bound)": (16.1, 21.3), "middle": (17.4, 23.0), "mean + spread (high bound)": (14.7 + 1.9 * 0.8 * 2.6, 20.2 + 1.9 * 0.8 * 3.0)}.items():
    for h, age in zip(heights, (AGE, AGE + SPAN)):
        c, s, inside = place(h, age)
        print(f"{label:27s} {h:.1f} m at {age:.0f}: class {c:.1f}, {s:.1f} m at 100{'' if inside else ' (off the table)'}; "
              f"light use x {exp(0.085 * (s - 24.4)):.2f} or {exp(0.040 * (s - 24.4)):.2f}")
print("needed: x", round(0.54 / 0.35, 2), "controls;  x", round(0.52 / 0.35, 2), "moderately thinned")
for age, got in ((50, 0.44), (70, 0.40), (90, 0.23)):
    base = 0.35 * exp(-0.0051 * (age - 57))
    print(f"class 6 at {age}: book {got}, rule at 20.8 m {base * exp(0.085 * (20.8 - 24.4)):.2f} or {base * exp(0.040 * (20.8 - 24.4)):.2f}, no site rule {base:.2f}")


def gustavsen(h100, age):
    return 128.229 * (h100 / 128.229) ** exp(4.70248 / age**0.47692 - 4.70248 / 100**0.47692)


for h, age in ((16.1, AGE), (17.5, AGE), (21.3, AGE + SPAN)):  # 17.5: top height as printed, Saarinen 2020 Table 1
    print(f"Gustavsen: {h} m at {age:.0f} is {128.229 * (h / 128.229) ** (1 / exp(4.70248 / age**0.47692 - 4.70248 / 100**0.47692)):.1f} m at 100")
for h100 in (24, 27):  # Myrtillus type, plain and its better end (Table 2)
    end = 16.1 + gustavsen(h100, AGE + SPAN) - gustavsen(h100, AGE)
    print(f"class {h100}: end height {end:.1f} m, not 21.3; wood gained {380.3 * end / 21.3 - 224:.0f} m3/ha, not 156")
print(f"weald's 95 to 97 m3/ha in 13 years is {95 * SPAN / 13:.0f} to {97 * SPAN / 13:.0f} in {SPAN:.1f}")
