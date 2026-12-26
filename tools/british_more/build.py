"""Writes src/weald/taxa/data/british_more.yaml: sycamore, hornbeam, wild cherry, crab apple for use with british15
("british15+british_more"). Each starts from a british15 analog, every inherited value marked prior; sourced values
replace them. Shade and waterlogging tolerance are Niinemets & Valladares 2006 App. A scores, (s - 1) / 4 as in
british15. Appends the sourced traits' classes to trait_classes.yaml.

uv run python tools/british_more/build.py
"""

import math
from pathlib import Path

import sys

import yaml

from weald.processes import rates

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "canopy"))
from traits import UNITS, canopy_traits, fol94_traits  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fire"))
import fire_traits as fire  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "warm"))
from kwitx import warm_trait  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "forclim"))
from b94_traits import kla_traits  # noqa: E402

DATA = Path(__file__).resolve().parents[2] / "src/weald/taxa/data"
NV = "niinemets2006tolerance App. A"
HUB3 = "huber2019projections ch. 3 Table S1 p. 176-177 kDMax1"
HUB4 = "huber2019projections ch. 4 Table S1.1 (expert judgement, A. Rudow)"
TM = "treemig2022template"
LPJ = "lpjguess2026europeins"
CANOPY = {"sycamore": ("Acer pseudoplatanus", "broad", None, None),
          "hornbeam": ("Carpinus betulus", "broad", None, None),
          "cherry": ("Acer campestre", "broad", "as the generic broadleaf group", None),
          "crab_apple": ("Acer campestre", "broad", "as the generic broadleaf group", None),
          "spruce": ("Picea abies", "spruce", "as Picea abies (Sitka spruce is not in Pretzsch 2014)", "as Picea abies")}
TM_MAXSEED = {"sycamore": 13787.5 * 40, "hornbeam": 3850.0 * 40}  # TreePars2 maxseed, as swiss30 builds it

TAXA = {
    "sycamore": ("Acer pseudoplatanus", "ash", 3.73, 1.10, {
        "d_max": (250, f"{HUB3} (Acer pseudoplatanus)", "sourced"),
        "kligha": (4, f"{TM} (Acer pseudoplatanus) kligha", "sourced"),
        "max_age": (550, f"{TM} (Acer pseudoplatanus)", "sourced"),
        "kddmin": (650, f"{HUB4}: Acer pseudoplatanus", "sourced"),
        "kdrtol": (0.25, f"{HUB4}: Acer pseudoplatanus", "sourced"),
        "gdd5min_est": (650, "prior: kddmin, as british15's priors", "prior"),
        "alpha_min": (0.33, "prior: as lime, the same Niinemets drought score (2.75)", "prior"),
        "agent": ("wind", "prior", "prior"),
    }),
    "hornbeam": ("Carpinus betulus", "lime", 3.97, 1.65, {
        "h_max": (27, f"{TM} (Carpinus betulus) kHMax", "sourced"),
        "d_max": (150, f"{HUB3} (Carpinus betulus)", "sourced"),
        "kligha": (3, f"{TM} (Carpinus betulus) kligha", "sourced"),
        "max_age": (220, f"{TM} (Carpinus betulus)", "sourced"),
        "kddmin": (950, f"{HUB4}: Carpinus betulus", "sourced"),
        "kdrtol": (0.16, f"{HUB4}: Carpinus betulus", "sourced"),
        "tcmin_est": (-8, f"{LPJ} (Car_bet)", "sourced"),
        "tcmin_surv": (-8, f"{LPJ} (Car_bet)", "sourced"),
        "gdd5min_est": (1200, f"{LPJ} (Car_bet)", "sourced"),
        "twmin_est": (5, f"{LPJ} (Car_bet)", "sourced"),
        "alpha_min": (0.33, "prior: LPJ-GUESS drought_tolerance (Car_bet), as british15", "prior"),
        "est_max": (0.15, f"{LPJ} shade class (intermediate)", "sourced"),
    }),
    "cherry": ("Prunus avium", "ash", 3.33, 1.19, {
        "h_max": (25, "prior", "prior"),
        "max_age": (100, "prior", "prior"),
        "alpha_min": (0.33, "prior: as hornbeam, the same Niinemets drought score (2.66)", "prior"),
        "agent": ("bird", "prior", "prior"),
        "disp_m": (None, "prior: as rowan (bird-dispersed)", "prior"),
        "seed_m2": (None, "prior: as rowan", "prior"),
    }),
    # Sitka spruce: LPJ-GUESS's Pic_sit for its climate, life and shade class; Nicoll 2006 for its anchorage (rates.CREG_A);
    # Booklet 48's yield-class curves for its height curve; the rest pine's, marked prior
    "spruce": ("Picea sitchensis", "pine", 3.0, 2.6, {
        "shade_tol": (0.5, f"guess: {LPJ} (Pic_sit) intermediate shade class, after Savill; not in Niinemets & Valladares", "prior"),
        "wl_tol": (0.4, "guess: about pine's; not in Niinemets & Valladares", "prior"),
        "tcmin_est": (-17, f"{LPJ} (Pic_sit)", "sourced"),
        "tcmin_surv": (-18, f"{LPJ} (Pic_sit)", "sourced"),
        "gdd5min_est": (450, f"{LPJ} (Pic_sit)", "sourced"),
        "twmin_est": (-1000, f"{LPJ} (Pic_sit): no summer limit", "sourced"),
        "max_age": (700, f"{LPJ} (Pic_sit) longevity", "sourced"),
        "est_max": (0.15, f"{LPJ} shade class (intermediate, Pic_sit)", "sourced"),
        "alpha_min": (0.5, "prior: LPJ-GUESS drought_tolerance (Pic_sit 0.5), as british15", "prior"),
        "kddmin": (450, "prior: LPJ-GUESS gdd5min_est (Pic_sit), not in Huber's table", "prior"),
        "canopy_yr": (35, "edwards1981yield (FC Booklet 48) Fig. 10: unthinned YC 12 at 2.0 m, top height 14.9 m at 35 years", "sourced"),
        "h_max": (60, "fitted with kg_peak_obs 1.05 (bench_box/sitka_fit.py): height pace only, to Booklet 48 Fig. 10's YC 12 top height", "fitted"),
        "agent": ("wind", "prior", "prior"),
    }),
    "crab_apple": ("Malus sylvestris", "rowan", 2.32, 1.68, {
        "h_max": (10, "prior", "prior"),
        "max_age": (100, "prior", "prior"),
        "alpha_min": (0.3, "prior: as hazel, the nearest Niinemets drought score (3.04 vs 3.16)", "prior"),
    }),
}
KLA_PRIOR = {"spruce": ("Picea abies", "as Picea abies"), "cherry": ("Sorbus aucuparia", "as rowan, a light-demanding bird-sown tree"),
             "crab_apple": ("Sorbus aucuparia", "as rowan, a light-demanding bird-sown tree")}
CLASS = {"d_max": ("published", "Huber 2019 kDMax1, the values his size mortality (eq. 10) was set with"),
         "kligha": ("published", "TreeMig template adult light class"), "max_age": ("published", None),
         "kddmin": ("published", None), "kdrtol": ("published", None), "h_max": ("published", None),
         "tcmin_est": ("published", None), "tcmin_surv": ("published", None), "gdd5min_est": ("published", None),
         "twmin_est": ("published", None), "canopy_yr": ("published", "years to 15 m top height in a yield table"),
         "tcmax_est": ("published", "ForClim kWiTX, Huber 2019 ch. 4 Table S1.1"),
         "kla94": ("published", "ForClim 1994 shade tolerance class"),
         "kly94": ("published", "ForClim 1994 shade tolerance class"),
         "fol94_a1": ("published", "ForClim 1994 foliage group mean curve"),
         "fol94_a2": ("published", "ForClim 1994 foliage group mean curve"), "est_max": ("published", "LPJ-GUESS shade class"),
         "seed_m2": ("adapted", "TreeMig maxseed divided by a_adult"),
         "shade_tol": ("adapted", "Niinemets & Valladares score 0-5 rescaled to 0-1"),
         "wl_tol": ("adapted", "Niinemets & Valladares score 0-5 rescaled to 0-1"),
         **{k: ("published", "Pretzsch 2014 crown projection allometry via Huber 2019 Table S4")
            for k in ("cpa_a1", "cpa_b1", "cpa_a2", "cpa_b2")},
         **{k: ("published", "ForClim foliage allometry by leaf type")
            for k in ("fol_a1max", "fol_a1min", "fol_a2", "fol_c1", "fol_c2")}}


def d_max_prior(h_max, shade_tol):
    s = rates.slope_coefs(9 - 8 * shade_tol)[0]
    return round(rates.D_REC + (h_max - rates.H0) * math.log(20) / s)


def main():
    b15 = yaml.safe_load((DATA / "british15.yaml").read_text())["taxa"]
    out, classes = {}, {}
    for name, (species, analog, shade, wl, over) in TAXA.items():
        tr = {k: {**v, "src": f"prior: as british15 {analog}", "method": "prior"} for k, v in b15[analog]["traits"].items()}
        tr["shade_tol"] = {"value": round((shade - 1) / 4, 3), "unit": "0..1", "src": f"{NV} ({species} {shade})",
                           "method": "sourced"}
        tr["wl_tol"] = {"value": round((wl - 1) / 4, 3), "unit": "0..1", "src": f"{NV} ({species} {wl})",
                        "method": "sourced"}
        for k, (v, src, m) in over.items():
            if v is None:
                v = b15["rowan"]["traits"][k]["value"]
            tr[k] = {**tr[k], "value": v, "src": src, "method": m}
        for k, (v, src, m) in canopy_traits(*CANOPY[name]).items():
            tr[k] = {"value": v, "unit": UNITS[k], "src": src, "method": m}
        for k, (v, src, m) in fol94_traits(species, name == "spruce").items():
            tr[k] = {"value": v, "unit": UNITS[k], "src": src, "method": m}
        for k, (v, src, m) in kla_traits(species, *KLA_PRIOR.get(name, (None, None))).items():
            tr[k] = {"value": v, "unit": "1 tolerant..9 intolerant", "src": src, "method": m}
        for k, (v, src, m) in warm_trait(species).items():
            tr[k] = {"value": v, "unit": "degC", "src": src, "method": m}
        if name == "spruce":  # LPJ-GUESS's own winter limit for Sitka, where ForClim has none
            tr["tcmax_est"] = {"value": 5.5, "unit": "degC", "src": f"{LPJ} (Pic_sit) tcmax_est", "method": "sourced"}
        for k, (v, src, m) in fire.fire_traits(name == "spruce").items():
            tr[k] = {"value": v, "unit": fire.UNITS[k], "src": src, "method": m}
        if name in TM_MAXSEED:
            tr["seed_m2"] = {**tr["seed_m2"], "value": round(TM_MAXSEED[name] / tr["a_adult"]["value"], 1),
                             "src": f"{TM} ({species}) maxseed over a_adult", "method": "sourced"}
        if "kligha" not in over:
            tr["kligha"] = {**tr["kligha"], "value": round(9 - 8 * tr["shade_tol"]["value"], 2),
                            "src": "derived: 9 - 8 shade_tol", "method": "derived"}
        if "d_max" not in over:
            tr["d_max"] = {**tr["d_max"], "value": d_max_prior(tr["h_max"]["value"], tr["shade_tol"]["value"]),
                           "src": "prior: D at 0.95 h_max on the kSMin curve", "method": "prior"}
        out[name] = {"species": species, "traits": tr}
        classes[name] = {k: {"class": CLASS[k][0], **({"note": CLASS[k][1]} if CLASS[k][1] else {})}
                         for k, v in tr.items() if v["method"] == "sourced"}
    doc = {"library": "british_more",
           "from": "tools/british_more/build.py. Four lowland trees and Sitka spruce beside british15; each starts from a british15 "
                   "analog, every inherited value marked prior.",
           "taxa": out}
    if "--write" not in sys.argv:  # other builders write into british_more.yaml too; a rebuild would drop their values
        raise SystemExit("british_more.yaml carries values other tools wrote; rebuild only with --write, and append a new kind instead")
    (DATA / "british_more.yaml").write_text(yaml.safe_dump(doc, sort_keys=False, width=120))
    tc = yaml.safe_load((DATA / "trait_classes.yaml").read_text())
    tc.update(classes)
    head = (DATA / "trait_classes.yaml").read_text().split("\n", 2)[:2]
    (DATA / "trait_classes.yaml").write_text("\n".join(head) + "\n" + yaml.safe_dump(tc, sort_keys=False, width=120))


if __name__ == "__main__":
    main()
