"""Read hazel_chain's json files: each kind's chain a ripe tree a year, link by link, over two spans; birch's turnover."""
import json, sys
import numpy as np

files = sys.argv[1:]
D = [json.load(open(f)) for f in files]
spans = [(31, 200), (201, 1000)]
L = ["seeds", "landed", "offer", "room", "light", "fit", "due", "placed", "to2m"]
for k in ("hazel", "elm", "oak", "birch"):
    for a, b in spans:
        tot = {x: [] for x in ["adults", "ripe_ca", "stems"] + L}
        for d in D:
            rows = [r for r in d["years_rows"] if a <= r["y"] < b]
            for x in tot:
                tot[x].append(np.mean([r[k][x] for r in rows]) if rows else 0.0)
        m = {x: float(np.mean(v)) for x, v in tot.items()}
        ad = max(m["adults"], 1e-9)
        ratio = lambda u, v: m[u] / m[v] if m[v] > 0 else float("nan")  # noqa: E731
        print(f"{k:6s} {a}-{b}: stems/ha {m['stems'] / D[0]['area_ha']:.1f} ripe/ha {m['adults'] / D[0]['area_ha']:.2f} crown m2/ripe {m['ripe_ca'] / ad:.1f}"
              f" | a ripe tree a yr: seed {m['seeds'] / ad:.3g} young_in_open {m['offer'] / ad:.3g} placed {m['placed'] / ad:.3g} to2m {m['to2m'] / ad:.3g}")
        print("        links: landed/seed %.3f  offer/landed %.3g  room %.3f  light(door) %.3f  fit %.3f  ground %.3f  placed/due %.3f  to2m/placed %.3f" % (
            ratio("landed", "seeds"), ratio("offer", "landed"), ratio("room", "offer"), ratio("light", "room"), ratio("fit", "light"),
            ratio("due", "fit"), ratio("placed", "due"), ratio("to2m", "placed")))
print("birch, mean of seeds, by 100 years:")
for y in range(100, 1001, 100):
    rs = [next((r for r in d["birch"] if r["y"] == y), None) for d in D]
    rs = [r for r in rs if r]
    if not rs:
        continue
    f = lambda x: np.mean([r[x] for r in rs if r[x] is not None])  # noqa: E731
    yrs = [r for d in D for r in d["years_rows"] if y - 100 <= r["y"] < y]
    rec = np.mean([r["birch"]["placed"] for r in yrs]) / D[0]["area_ha"]
    up = np.mean([r["birch"]["to2m"] for r in yrs]) / D[0]["area_ha"]
    dead = {c: np.mean([r["birch"]["dead"][c] for r in yrs]) / D[0]["area_ha"] for c in yrs[0]["birch"]["dead"] if c != "deaths"}
    dead = {c: round(v, 1) for c, v in dead.items() if v >= 0.05}
    print(f"  {y}: stems/ha {f('stems_ha'):.0f}, over 7 cm {f('stems_7cm_ha'):.0f}, trunk {f('ba_ha'):.1f} m2/ha, dbh 10/50/90% {rs[0]['d_q']},"
          f" over 7 cm aged 10/50/90% {rs[0]['age_q_7cm']} (oldest {f('age_max_7cm'):.0f}), born after year 100 {f('share_7cm_born_after_100'):.2f};"
          f" a ha a yr: placed {rec:.1f}, to 2 m {up:.1f}, dead {dead}")
