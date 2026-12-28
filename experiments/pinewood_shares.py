"""Building. What share of the trunk do pine, birch and rowan hold in the 17 open Scottish pinewoods, and is it more on deep
peat (issue 2)? Live native stems from 5 cm, 1971 and 2018-22, each survey apart. See pinewood_shares.yaml.

uv run python tools/pinewoods/fetch_open.py DIR; uv run python experiments/pinewood_shares.py DIR"""
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/pinewoods"))
from practice import NONNATIVE, OPEN, site_id, taxon
from score import plots

WOODS = [s for s in OPEN if s != 20]  # Achnashellach: a sixth of its trunk was foreign conifers in 1971 (plan-2026-12-22.md)
NEAR_BOXES = (8, 9)  # Black Wood of Rannoch and Meggernie: the two that lie in palimpsest's boxes
KINDS = ("pine", "birch", "rowan", "other")
PEAT = 40.0  # cm of organic layer in the 1971 pit


def rows(p):
    with open(p, newline="", encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)


def trunk(path, sk, pk, dk, spk, deadk, dead, keep):
    """{(wood, plot): m2/ha by kind}, the foreign trunk by plot, and names weald does not know."""
    ba, foreign, odd = {k: np.zeros(4) for k in keep}, defaultdict(float), Counter()
    small = {k: np.zeros(4) for k in keep}  # stems/ha of 5 to 10 cm
    for r in rows(path):
        if not r[pk].strip():
            continue
        k = (site_id(r[sk]), int(float(r[pk])))
        try:
            d = float(r[dk])
        except ValueError:
            continue
        if k not in keep or not d >= 5 or dead(r[deadk]):
            continue
        a, sp = np.pi * (d / 200) ** 2 / 0.02, r[spk].strip()
        t = taxon(sp)
        if sp.startswith(NONNATIVE):
            foreign[k] += a
            continue
        if t is None:
            odd[sp or "no name"] += 1
            if not sp:
                continue
        i = KINDS.index(t) if t in KINDS else 3
        ba[k][i] += a
        small[k][i] += (d < 10) / 0.02
    return ba, foreign, odd, small


def share(x):
    return 100 * x / x.sum() if x.sum() > 0 else np.full(4, np.nan)


def told(v):
    """Mean of the woods and its 95 % range, the woods drawn again."""
    v = np.asarray([x for x in v if np.all(np.isfinite(x))])
    rng = np.random.default_rng(0)
    b = np.array([v[rng.integers(0, len(v), len(v))].mean(0) for _ in range(4000)])
    return v.mean(0), np.percentile(b, [2.5, 97.5], axis=0), len(v)


def main(d):
    names = {site_id(r["SITEID"]): r["SITE_NAME"].split(",")[0] for r in rows(d / "scots_pine_2022_sites.csv")}
    spruced = {s for s, n in names.items() if n in ("Glen Orchy", "Ardgour")}
    assert len(spruced) == 2
    p71 = {k for k in plots(d / "PINEWOODS1971_SITE_INFO.csv", "Site_no", "Plot_no") if k[0] in WOODS}
    p22 = {k for k in plots(d / "scots_pine_2022_site_info.csv", "SITE_NO_SP", "PLOT_NO") if k[0] in WOODS}
    both = p71 & p22
    get = {1971: trunk(d / "PINEWOODS1971_TREE_DATA.csv", "Site_no", "Plot_no", "DBH", "Species", "Dead", lambda v: v.strip() == "D", p71),
           2022: trunk(d / "scots_pine_2022_tree_data.csv", "SITE_NO", "PLOT_NO", "DBH", "SPECIES", "DEAD", lambda v: v.strip().lower() == "yes", p22)}
    pit = {}
    for r in rows(d / "PINEWOODS1971_SOIL_DATA.csv"):
        if r["Plot_no"].strip():
            low, up = (float(r[c]) if r[c].strip() else 0.0 for c in ("Organic_to", "Organic_from"))
            pit[site_id(r["Site_no"]), int(float(r["Plot_no"]))] = low - up >= PEAT
    wood = {}
    for y, (ba, foreign, odd, small) in get.items():
        print(f"\n{y}: {len(ba)} plots; names weald does not hold (put with other native kinds): {dict(odd)}")
        mean = {s: np.mean([v for k, v in ba.items() if k[0] == s], 0) for s in WOODS}
        wood[y] = {s: share(v) for s, v in mean.items()}
        for s in WOODS:
            n = sum(k[0] == s for k in ba)
            print(f"  {s:3d} {names[s][:26]:26s} {n:3d} plots {mean[s].sum():5.1f} m2/ha native, {sum(v for k, v in foreign.items() if k[0] == s) / n:4.1f} foreign;"
                  f" pine, birch, rowan, other % {np.round(wood[y][s]).tolist()}")
        for lab, ws in (("17 woods", WOODS), ("without the two filled with spruce", [s for s in WOODS if s not in spruced])):
            m, r, n = told([wood[y][s] for s in ws])
            print(f"  {lab}: mean of {n} woods {np.round(m, 1).tolist()}, 95 % {np.round(r, 1).tolist()}, median {np.round(np.nanmedian([wood[y][s] for s in ws], 0), 1).tolist()}")
            print(f"    pooled trunk {np.round(share(sum(mean[s] for s in ws)), 1).tolist()}; pine at 88 % or more in {sum(wood[y][s][0] >= 88 for s in ws)}")
        print("  stems of 5 to 10 cm, all plots, by kind", np.round(share(sum(small.values())), 1).tolist(), "stems/ha", np.round(sum(small.values()) / len(small)).tolist())
        for lab, on in (("deep peat", True), ("shallower", False)):
            ks = [k for k in ba if k in pit and pit[k] == on]
            print(f"  {lab}: {len(ks)} plots, {sum(ba[k].sum() > 0 for k in ks)} with trunk, mean {np.mean([ba[k].sum() for k in ks]):.1f} m2/ha, pooled % {np.round(share(sum(ba[k] for k in ks)), 1).tolist()}")
        # looked at after the forecast's four counts: how sure one wood is, and what stands young under a closed wood
        for s in NEAR_BOXES:
            v = np.array([ba[k] for k in ba if k[0] == s])
            rng = np.random.default_rng(0)
            b = [share(v[rng.integers(0, len(v), len(v))].sum(0))[0] for _ in range(4000)]
            print(f"  {names[s]}: pine {share(v.sum(0))[0]:.0f} %, 95 % {np.round(np.nanpercentile(b, [2.5, 97.5])).tolist()}, its plots drawn again")
        for lab, lo, hi in (("under 10", 0, 10), ("10 to 30", 10, 30), ("30 or more", 30, 1e9)):
            ks = [k for k in ba if lo <= ba[k].sum() < hi]
            print(f"  plots with {lab} m2/ha: {len(ks)}; stems/ha of 5 to 10 cm by kind {np.round(np.mean([small[k] for k in ks], 0)).tolist()}, trunk % {np.round(share(sum(ba[k] for k in ks))).tolist()}")
        gap = []
        for s in WOODS:
            a, b = (share(sum((ba[k] for k in ba if k[0] == s and pit.get(k) is on), np.zeros(4))) for on in (True, False))
            gap.append(a - b)
        m, r, n = told(gap)
        print(f"  deep peat less shallower, within a wood, {n} woods with trunk on both: {np.round(m, 1).tolist()}, 95 % {np.round(r, 1).tolist()}")
    a, b = ({s: share(np.mean([get[y][0][k] for k in both if k[0] == s], 0)) for s in WOODS} for y in (1971, 2022))
    for lab, ws in (("17 woods", WOODS), ("without the two filled with spruce", [s for s in WOODS if s not in spruced])):
        m, r, n = told([b[s] - a[s] for s in ws])
        print(f"\nchange 1971 to 2018-22 on {sum(k[0] in ws for k in both)} plots seen twice, {lab} ({n}): {np.round(m, 1).tolist()}, 95 % {np.round(r, 1).tolist()}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
