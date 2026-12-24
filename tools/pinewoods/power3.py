"""Scenario power of the pass rule on the eligible open woods (sealed extract only).
Outer: 300 pseudo-tests of 9 woods, each with a fresh paired plot draw standing in for a new survey; B1 cross-fitted on the
other eligible woods. Predictions fixed per wood: weald = true wood value x exp(e), e ~ N(0, s), for a range of s.
Inner: 400 paired plot resamples of the 9 woods (same indices for starts, observations and baselines) give the
95% interval of dMAE = MAE(baseline) - MAE(weald); an outcome passes if its 2.5th percentile is above 0."""
import csv, os
import numpy as np
O = os.path.join(os.environ["PINEWOODS_DIR"], "open", "")
OPEN = {1, 2, 3, 5, 7, 8, 9, 10, 14, 16, 17, 18, 20, 22, 24, 25, 26, 27}
NN = ("Larix", "Picea", "Pseudotsuga", "Pinus contorta", "Abies", "Tsuga", "Thuja", "Chamaecyparis", "Pinus nigra")
def rows(f):
    with open(O + f, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))
def plots(f, sk, pk):
    out = {}
    for r in rows(f):
        if not r[pk].strip():
            continue
        s, p = int(float(r[sk])), int(float(r[pk]))
        assert s in OPEN
        if p <= 16:
            out.setdefault(s, set()).add(p)
    return out
p71 = plots("PINEWOODS1971_SITE_INFO.csv", "Site_no", "Plot_no"); p22 = plots("scots_pine_2022_site_info.csv", "SITE_NO_SP", "PLOT_NO")
def trees(f, sk, pk, dk, sp, dead, isdead):
    out = {}
    for r in rows(f):
        try:
            d = float(r[dk])
        except ValueError:
            continue
        if d < 5 or isdead(r[dead]) or r[sp].startswith(NN) or not r[sp].strip():
            continue
        if not r[pk].strip():
            continue
        k = (int(float(r[sk])), int(float(r[pk])))
        ba, n = out.get(k, (0.0, 0))
        out[k] = (ba + np.pi * (d / 200) ** 2, n + 1)
    return out
t71 = trees("PINEWOODS1971_TREE_DATA.csv", "Site_no", "Plot_no", "DBH", "Species", "Dead", lambda v: v.strip() == "D")
t22 = trees("scots_pine_2022_tree_data.csv", "SITE_NO", "PLOT_NO", "DBH", "SPECIES", "DEAD", lambda v: v.strip().lower() == "yes")
ELIG = sorted(s for s in OPEN if s != 20)  # 1971 non-native share > 0.10
W = {}
for s in ELIG:
    both = sorted(p71[s] & p22[s])
    a = np.array([[t71.get((s, q), (0, 0))[0] / 0.02, t71.get((s, q), (0, 0))[1] / 0.02] for q in both])
    b = np.array([[t22.get((s, q), (0, 0))[0] / 0.02, t22.get((s, q), (0, 0))[1] / 0.02] for q in both])
    W[s] = (a, b)
truth = {s: W[s][1].mean(0) for s in ELIG}
rng = np.random.default_rng(1)
def draw(s):
    a, b = W[s]; i = rng.integers(0, len(a), len(a)); return a[i], b[i]
def b1_from(train):
    return np.median([W[s][1].mean(0) / np.maximum(W[s][0].mean(0), 1e-9) for s in train], axis=0)
import sys
NW, PM = int(sys.argv[1]), int(sys.argv[2])  # woods in a test; plot multiplier
SIGMAS = (0.10, 0.25)
res = {s: [] for s in SIGMAS}
for _ in range(200):
    idx = rng.choice(ELIG, NW, replace=NW > 9)
    mult = b1_from([s for s in ELIG if s not in set(idx)] or ELIG)
    real = []
    for s in idx:
        a, b = W[s]; i = rng.integers(0, len(a), len(a) * PM); real.append((a[i], b[i], s))
    for sg in SIGMAS:
        pred = np.array([truth[s][0] * np.exp(rng.normal(0, sg)) for *_, s in real])
        d = []
        for _ in range(300):
            o71, o22 = [], []
            for a, b, _s in real:
                i = rng.integers(0, len(a), len(a)); o71.append(a[i, 0].mean()); o22.append(b[i, 0].mean())
            o71, o22 = np.array(o71), np.array(o22)
            mw = np.abs(pred - o22).mean()
            d.append([np.abs(o71 - o22).mean() - mw, np.abs(o71 * mult[0] - o22).mean() - mw])
        lo = np.percentile(np.array(d), 2.5, axis=0)
        res[sg].append(bool((lo > 0).all()))
print(f"woods {NW}, plots x{PM}: " + ", ".join(f"s={sg}: {np.mean(res[sg]):.2f}" for sg in SIGMAS))
