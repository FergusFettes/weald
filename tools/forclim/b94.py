"""ForClim as Bugmann 1994 printed it (ETH Diss. 10638, ch. 3 and the program listing), run on weald's synthetic
sites so it can be set beside weald. Equation numbers are the thesis's.

Departures, all forced by what the sources leave out or by the shared climate:
- trees are individuals, so the unprinted MergeCohorts and the sapling pooling below LAI 1 do not arise;
- climate is the site's long-run mean year from weald's SyntheticGround (no weather draws), as weald's default;
  uDrStr = 1 - AET/PET from its Thornthwaite-Mather bucket (aet_pet_tm), weighted over soil classes;
- available nitrogen is held at 100 kg/ha, as Bugmann ran ForClim-P alone (p. 102);
- no immigration delay; every species can seed from year 0.

Species parameters: Tab. 3.10-3.11 (p. 84) as transcribed in species.csv (Bugmann1994 rows), passed by --species.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

# general parameters, Tab. 3.12 (p. 85)
K_BRPR, K_ESTP, K_ESTNR, K_INITDBH, K_PATCH, K_LATT = 5.0, 0.1, 0.006, 1.27, 833.3, 0.25
K_DEATHP, K_MINREL, K_MINABS, K_SGRYRS, K_SLOWGRP = 4.605, 0.10, 0.03, 2, 0.368
U_AVN = 100.0
KN = {1: (-0.016, 2.245), 2: (-0.022, 30.605), 3: (-0.016, 43.973)}  # Tab. 3.13
K_DTT, K_DAYS = 5.5, 30.5
GCORR = np.array([(-20, 0), (-10, 0), (-5, 1.28), (-2.5, 3.3), (0, 8.52), (2.5, 22.02), (5.24, 62.56), (7.5, 39.0),
                  (10, 23.12), (12.5, 13.71), (16.11, 6.45), (17.5, 9.76)], float)  # Tab. 3.9
N_BINS = 600  # 10 cm height classes above breast height (listing)


def load_species(path, names):
    rows = {r["latin"]: r for r in csv.DictReader(open(path)) if r["source"].startswith("Bugmann1994")}
    sp = [rows[n] for n in names]
    f = lambda k: np.array([float(r[k]) for r in sp])  # noqa: E731
    wit = np.array([-1e9 if r["kWiT_C"] in ("none", "") else float(r["kWiT_C"]) for r in sp])
    return dict(name=names, hmax=f("kHMax_cm"), dmax=f("kDMax_cm"), g=f("kG_cm_yr"), amax=f("kAMax_yr"),
                la=f("kLa_1to9"), ly=f("kLy_1to9"), ddmin=f("kDDMin"), ddmax=f("kDDMax"), wit=wit, drt=f("kDrT"),
                ntol=f("kNTol").astype(int), brow=f("kBrow"), a1=f("kA1"), a2=f("kA2"), c2=f("kC2"))


WEALD = {"Betula pendula": "birch", "Pinus silvestris": "pine", "Corylus avellana": "hazel", "Quercus robur": "oak",
         "Ulmus scabra": "elm", "Alnus glutinosa": "alder", "Tilia cordata": "lime", "Fraxinus excelsior": "ash",
         "Fagus silvatica": "beech", "Populus tremula": "aspen", "Taxus baccata": "yew", "Sorbus aucuparia": "rowan"}
SWAPS = ("light", "combine", "leaf", "deaths", "recruit", "growth")


def weald_traits(names):
    """weald's own values for the same taxa (british15), for the rule swaps."""
    from weald.processes import rates
    from weald.taxa.library import load
    L = load("british15")
    idx = [L.names.index(WEALD[n]) for n in names]
    t = L.arrays(("h_max", "a_adult", "cast", "lc", "est_max"))
    t = {k: np.asarray(v, float)[idx] for k, v in t.items()}
    bound = rates.bind(L.arrays(rates.BOUND_TRAITS))
    t |= {k: np.asarray(bound[k], float)[idx] for k in ("r", "mort_bg")}
    d_ref = rates._dbh_np(0.9 * t["h_max"], t["h_max"])
    return t | {"coef": t["a_adult"] / d_ref**1.5, "k": -np.log(t["cast"]) / rates.LAI_CLOSED, "mort": t["mort_bg"]}


def weald_dbh(h, h_max):
    from weald.processes import rates
    return rates._dbh_np(h, h_max) + 0.5 * (h > 0)


def site_climate(site):
    from weald.ground.synthetic import SyntheticGround
    f = SyntheticGround.sites([site], patches=1).forcing(range(1))
    tas = np.asarray(f["tas"])[0, 0, 0]
    w = np.asarray(f["site_fraction"])[0, 0, 0]
    aet_pet = float((np.asarray(f["aet_pet_tm"])[0, 0, 0] * w).sum() / w.sum())
    uwit = float(min(tas[11], tas[0], tas[1]))  # eq. 3.71
    udd = float((np.maximum(tas - K_DTT, 0) * K_DAYS + np.interp(tas, GCORR[:, 0], GCORR[:, 1])).sum())  # eq. 3.72
    return dict(uwit=uwit, udd=udd, udr=1 - aet_pet)


def factors(sp, cl):
    """Species growth factors that do not depend on the tree: degree days, soil moisture, nitrogen (eqs. 3.25-3.27)."""
    dd = np.maximum(4 * (cl["udd"] - sp["ddmin"]) * (sp["ddmax"] - cl["udd"]) / (sp["ddmax"] - sp["ddmin"]) ** 2, 0)
    sm = np.sqrt(np.maximum(1 - cl["udr"] / sp["drt"], 0))
    k1 = np.array([KN[t][0] for t in sp["ntol"]]); k2 = np.array([KN[t][1] for t in sp["ntol"]])
    sn = np.maximum(1 - np.exp(k1 * (U_AVN - k2)), 0)
    return dd, sm, sn


def run(sp, cl, years, patches, seed, cap=800, record_from=None, swaps=frozenset(), w=None):
    """swaps: ForClim rules replaced by weald's (SWAPS), with weald's traits w for the same taxa."""
    from weald.processes import rates
    rng = np.random.default_rng(seed)
    expo = 0.5 if "combine" in swaps else 1 / 3
    growth_h = "growth" in swaps
    S = len(sp["name"])
    b2 = 2 * (sp["hmax"] - 137) / sp["dmax"]
    b3 = b2 / (2 * sp["dmax"])  # positive, subtracted (listing)
    gdd, gsm, gsn = factors(sp, cl)
    other = gdd * gsm * gsn
    thres = np.where(sp["ly"] < 5, 0.025 * (sp["ly"] - 1), 0.1 * sp["ly"] - 0.4)  # eqs. 3.2-3.3
    est_ok_sp = (cl["uwit"] >= sp["wit"]) & (sp["ddmin"] < cl["udd"]) & (cl["udd"] < sp["ddmax"])
    birth_nr = int(K_ESTNR * K_PATCH + 0.5)
    P = patches
    Hm = np.zeros((P, cap))  # height, m, when weald's growth rule is swapped in
    D = np.zeros((P, cap)); s = np.zeros((P, cap), int); alive = np.zeros((P, cap), bool); sgr = np.zeros((P, cap), int)
    rec = []
    for yr in range(years):
        # stand characteristics at the start of the year (eqs. 3.13, 3.18-3.21)
        if growth_h:
            D = np.where(alive, weald_dbh(Hm, w["h_max"][s]), 0.0)
            H = 100 * Hm
        else:
            H = 137 + b2[s] * D - b3[s] * D * D
        if "leaf" in swaps:  # weald: crown area x LAI_CROWN, extinction from cast
            fa = np.where(alive, w["k"][s] * w["coef"][s] * D**1.5 * rates.LAI_CROWN, 0.0) / K_LATT
        else:
            fa = np.where(alive, sp["c2"][s] * sp["a1"][s] * D ** sp["a2"][s], 0.0)
        ib = np.clip(((H - 137) // 10).astype(int), 0, N_BINS - 1)
        prof = np.zeros((P, N_BINS))
        np.add.at(prof, (np.repeat(np.arange(P), cap), ib.ravel()), fa.ravel())
        cum = np.cumsum(prof[:, ::-1], 1)[:, ::-1] / K_PATCH
        gal = np.exp(-K_LATT * np.take_along_axis(cum, ib, 1))
        floor = np.exp(-K_LATT * cum[:, 0])
        # mortality (eqs. 3.29-3.34; listing >= kSGrYrs)
        u1, u2 = rng.random((P, cap)), rng.random((P, cap))
        if "deaths" in swaps:  # weald: ln(100)/max_age, stress after SLOW_YEARS slow years
            die = alive & ((u1 <= w["mort"][s]) | ((sgr >= rates.SLOW_YEARS) & (u2 <= K_SLOWGRP)))
        else:
            die = alive & ((u1 <= K_DEATHP / sp["amax"][s]) | ((sgr >= K_SGRYRS) & (u2 <= K_SLOWGRP)))
        alive &= ~die
        # growth (eqs. 3.15, 3.22-3.24, 3.28)
        gl1 = 1 - np.exp(-4.64 * (gal - 0.05))
        gl9 = 2.24 * (1 - np.exp(-1.136 * (gal - 0.08)))
        galgf = np.maximum(gl1 + (sp["la"][s] - 1) * (gl9 - gl1) / 8, 0)
        if "light" in swaps:
            lc = w["lc"][s]
            galgf = np.clip((1 - np.exp(-rates.LIGHT_K * (gal - lc))) / (1 - np.exp(-rates.LIGHT_K * (1 - lc))), 0, 1)
        fe = (galgf * other[s]) ** expo
        if growth_h:  # weald: dh = r h (1 - h/h_max) R in four substeps, dbh from height
            hh = Hm.copy()
            for _ in range(4):
                hh = hh + w["r"][s] * hh * np.clip(1 - hh / w["h_max"][s], 0, 1) * fe / 4
            Hm_new = np.where(alive, hh, 0.0)
            dinc = np.where(alive, weald_dbh(Hm_new, w["h_max"][s]) - D, 0.0)
        else:
            dmax_inc = sp["g"][s] * D * (1 - H / sp["hmax"][s]) / (274 + 3 * b2[s] * D - 4 * b3[s] * D * D)
            dinc = np.where(alive, np.maximum(dmax_inc, 0) * fe, 0.0)
        slow = (dinc < K_MINABS) | (fe < K_MINREL)
        sgr = np.where(alive & slow, sgr + 1, 0)
        # establishment (eqs. 3.1-3.7), light from the start of the year; one browsing draw per patch
        bu = rng.random(P)[:, None]
        ok = (est_ok_sp[None] & (floor[:, None] >= thres[None]) & ~(bu < (sp["brow"] - 1) * K_BRPR / 30)
              & (rng.random((P, S)) < K_ESTP))
        nnew = np.where(ok, (rng.random((P, S)) * birth_nr).astype(int) + 1, 0)
        if "recruit" in swaps:  # weald: est_max shares of one cap, times light response at the floor; climate flags kept
            lcf = np.clip((1 - np.exp(-rates.LIGHT_K * (floor[:, None] - w["lc"][None]))) /
                          (1 - np.exp(-rates.LIGHT_K * (1 - w["lc"][None]))), 0, 1)
            lam = w["est_max"][None] * min(1.0, rates.EST_CAP / w["est_max"].sum()) * lcf * est_ok_sp[None] * K_PATCH
            nnew = rng.poisson(lam)
        D = np.where(alive, D + dinc, 0.0)
        if growth_h:
            Hm = Hm_new
        for p in np.nonzero(nnew.sum(1))[0]:
            free = np.nonzero(~alive[p])[0]
            want = np.repeat(np.arange(S), nnew[p])
            if len(want) > len(free):
                raise RuntimeError("tree capacity exceeded; raise cap")
            idx = free[: len(want)]
            alive[p, idx], D[p, idx], s[p, idx], sgr[p, idx] = True, K_INITDBH, want, 0
            if growth_h:
                Hm[p, idx] = rates.H0
                D[p, idx] = weald_dbh(np.full(len(idx), rates.H0), w["h_max"][want])
        if record_from is not None and yr >= record_from:
            rec.append(stand(sp, D, s, alive, floor))
    return rec


def stand(sp, D, s, alive, floor):
    ba = np.where(alive, np.pi / 4 * (D / 100) ** 2, 0.0) * 1e4 / K_PATCH  # m2/ha per tree slot
    S = len(sp["name"])
    ba7 = np.where(D >= 7, ba, 0.0)
    by_sp = np.stack([np.where(s == k, ba7, 0).sum(1) for k in range(S)], 1)  # (P, S)
    return dict(ba7=ba7.sum(1), ba_all=ba.sum(1), big80=np.where(D >= 80, ba7, 0).sum(1), by_sp=by_sp,
                stems7=(alive & (D >= 7)).sum(1) * 1e4 / K_PATCH, floor=floor)


def summarise(rec, sp):
    ba7 = np.stack([r["ba7"] for r in rec]); big = np.stack([r["big80"] for r in rec])
    fl = np.stack([r["floor"] for r in rec]); bys = np.stack([r["by_sp"] for r in rec]).mean((0, 1))
    closed = fl[ba7 >= 20]
    lead = int(bys.argmax())
    return dict(ba7=round(float(ba7.mean()), 1), ba_all=round(float(np.mean([r["ba_all"].mean() for r in rec])), 1),
                stems7=round(float(np.mean([r["stems7"].mean() for r in rec]))),
                big80=round(float(big.sum() / max(ba7.sum(), 1e-9)), 3),
                floor_pct=round(100 * float(fl.mean()), 1),
                floor_closed_pct=f"{100 * np.median(closed):.1f} ({100 * np.percentile(closed, 10):.1f}-{100 * np.percentile(closed, 90):.1f})" if closed.size else "",
                leader=sp["name"][lead].split()[0] + " " + sp["name"][lead].split()[1][:4],
                leader_share=round(float(bys[lead] / bys.sum()), 2) if bys.sum() > 0 else 0.0,
                shares=" ".join(f"{sp['name'][k].split()[0][:5]}:{bys[k] / bys.sum():.2f}" for k in np.argsort(-bys)[:5]))


BRITISH = ["Betula pendula", "Pinus silvestris", "Corylus avellana", "Quercus robur", "Ulmus scabra",
           "Alnus glutinosa", "Tilia cordata", "Fraxinus excelsior", "Fagus silvatica", "Populus tremula",
           "Taxus baccata", "Sorbus aucuparia"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--species-csv", type=Path, default=Path.home() / "tmp/forclim/species.csv")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--years", type=int, default=1200)
    ap.add_argument("--record", type=int, default=1000)
    ap.add_argument("--patches", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--sites", nargs="*")
    ap.add_argument("--swap", nargs="*", default=[], choices=SWAPS)
    a = ap.parse_args()
    from weald.bench.common import PROBES
    sites = {n: PROBES[n] for n in ("mesic", "cold", "dry", "warm")}
    sites |= {f"Britain {t:g} C {p} mm": {"t_mean": t, "precip": p, "soil_depth": 1.0}
              for t in (8.0, 9.5, 11.0) for p in (550, 600, 700)}
    sp = load_species(a.species_csv, BRITISH)
    w = weald_traits(BRITISH) if a.swap else None
    rows = []
    for name, site in sites.items():
        if a.sites and name not in a.sites:
            continue
        cl = site_climate(site)
        rec = run(sp, cl, a.years, a.patches, a.seed, record_from=a.record, swaps=frozenset(a.swap), w=w)
        rows.append(dict(swap="+".join(a.swap) or "none", site=name, **{k: round(v, 2) for k, v in cl.items()}, **summarise(rec[::10], sp)))
        print(rows[-1], flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
