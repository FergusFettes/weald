"""Ages of weald's waiting seedlings, by floor light, from rates.py's own tables (#115, ash-waiting). Arithmetic, no run.

uv run python experiments/ash_bank.py
"""
import numpy as np

from weald.processes import rates as R

L = np.array([0.02, 0.05, 0.10, 0.20, 0.50])
def shade(curve, x):
    return np.interp(x, R.SEEDLING_LIGHTS, curve)
def wait(kind, x):
    c = R.SEEDLING_SHADE[R.SEEDLING_SHADE_AS.get(kind, kind)]
    return R.SEEDLING_YEARS[kind] / shade(c, x)
print("ash in weald: years from seed to 1.3 m, and cm gained a year, by floor light (r_site 1)")
for x in L:
    T = wait("ash", x)
    print(f"  light {x:4.0%}: {T:5.1f} years, {130 / T:4.1f} cm a year")
print("\nmeasured (ash-under-roof-1): 0.7 to 0.8 cm a year under a dense closed roof, 1 to 2 under a thin one, 10 years in an opening")
print("so at 5 % light weald grows ash", f"{130 / wait('ash', 0.05) / 0.75:.1f}", "times the counted closed-roof rate")
print("\nif weald grew ash at the counted rates, years to 1.3 m: closed 0.75 cm/yr ->", f"{130 / 0.75:.0f}", "; thin roof 1.5 ->", f"{130 / 1.5:.0f}")
print("\nhow much of a bank is left, and its mean age, with deaths a year while waiting (today: none)")
for d in (0.0, 0.06, 0.10, 0.13):
    out = []
    for x in (0.05, 0.10, 0.20):
        T = wait("ash", x)
        a = np.arange(0, T)
        w = (1 - d) ** a
        out.append(f"light {x:3.0%}: {(1 - d) ** T:6.1%} get through, bank mean age {(a * w).sum() / w.sum():4.1f} yr")
    print(f"  deaths {d:4.0%}: " + " | ".join(out))
print("\nevery kind at 5 % light: years waiting, and the share that would get through at 0.10 a year")
for k in sorted(R.SEEDLING_YEARS, key=lambda k: -wait(k, 0.05)):
    T = wait(k, 0.05)
    print(f"  {k:11s} {R.SEEDLING_YEARS[k]:5.1f} yr open, {T:6.1f} yr at 5 % light, {(1 - 0.10) ** T:6.1%} through")
