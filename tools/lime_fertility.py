"""Chance that lime's flowers are fertilised in a year, from the mean daily maximum of its flowering months.

Pigott & Huntley 1981 (New Phytol 87), pp. 829-834 and Paxman's appendix: pollen tubes need 30 degree-hours above
19 C within 3 consecutive days of flowering; a day's degree-hours follow from its maximum by a cosine about a 15 C
mean. Daily maxima about the monthly mean are taken as AR(1) with the spread and lag-1 correlation (consecutive days) of daily Central
England maxima in July and August 1961-1990 (HadCET); flowering lasts up to 2 weeks (p. 821), taken as 15 days.
Prints the table weald.processes.rates.LIME_TX and LIME_P hold.

    uv run python tools/lime_fertility.py CET_DIR/maxtemp_daily.txt
"""
import sys

import numpy as np
import pandas as pd


def degree_hours(t):
    a = np.maximum(np.asarray(t, float) - 15, 1e-9)
    ht = np.arccos(np.clip(4 / a, -1, 1))
    return np.where(a > 4, (2 * a * np.sin(ht) - 8 * ht) / 0.2618, 0.0)


def main(path, days=15, n=200_000):
    d = pd.read_csv(path, sep=r"\s+")
    d["Date"] = pd.to_datetime(d["Date"])
    d = d.set_index("Date")["Value"]
    d = d[(d > -90) & d.index.month.isin([7, 8]) & (d.index.year >= 1961) & (d.index.year <= 1990)]
    an = d - d.groupby([d.index.year, d.index.month]).transform("mean")
    nxt = (an.index[1:] - an.index[:-1]) == pd.Timedelta(days=1)  # consecutive days only, not 31 Aug -> 1 Jul
    sd, rho = float(an.std()), float(np.corrcoef(an.values[:-1][nxt], an.values[1:][nxt])[0, 1])
    rng = np.random.default_rng(0)
    e = np.zeros((n, days))
    e[:, 0] = rng.normal(0, sd, n)
    for i in range(1, days):
        e[:, i] = rho * e[:, i - 1] + rng.normal(0, sd * np.sqrt(1 - rho**2), n)
    tx = np.arange(10.0, 24.01, 0.5)
    p = []
    for t in tx:
        y = degree_hours(t + e)
        three = y[:, :-2] + y[:, 1:-1] + y[:, 2:]
        p.append(float((three >= 30).any(1).mean()))
    print(f"# sd {sd:.2f} C, lag-1 r {rho:.2f}")
    print("LIME_TX = (" + ", ".join(f"{t:g}" for t in tx) + ")")
    print("LIME_P = (" + ", ".join(f"{q:.3f}" for q in p) + ")")


if __name__ == "__main__":
    main(sys.argv[1])
