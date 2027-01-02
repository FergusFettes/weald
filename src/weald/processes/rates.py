"""Pure rate functions shared by every representation.

Arguments are arrays already broadcast against each other: tree height `h`, per-taxon parameters
`p[...]` (gathered or broadcast by the representation), and driver factors. Nothing here knows
whether a tree is a bin or an individual.
"""

from __future__ import annotations

import math
from statistics import NormalDist

import jax
import jax.numpy as jnp
import jax.scipy.stats
import numpy as np
from jax.scipy.special import ndtr, ndtri

from .registry import register

H0 = 1.3  # recruit height, m (ForClim's 1.27 cm dbh at breast height)
LAYER_M = 1.0  # light layer thickness, m
N_LAYERS = 48
LAI_CLOSED = 5.0  # leaf area index of a closed canopy, used to turn `cast` into an extinction; prior
LAI_CROWN = 3.0  # leaf area per m2 of crown; prior
CANOPIES = ("weald", "pretzsch_l1", "pretzsch_l2", "forclim1994", "forclim2009")
CPA_MAX = 400.0  # m2, the cap on one crown's projection (huber2019projections ch. 3 Fig. S9)
K_LATT = 0.25  # ForClim kLAtt (huber2019projections ch. 1 Table 1)
MAX_LAI = 11.98  # kLAImax, double-sided (Didion et al. 2009 p. 1094); ForClim leaf areas are double-sided
A_CLGF = 4 / 3  # crown length growth factor slope (Didion et al. 2009 eq. 5)
ALLOM_S = 1.2  # initial slope of height on dbh, m per cm (ForClim form); prior
X_MAX = 0.9  # height share of h_max at which dbh stops growing; prior
STRESS_P = 0.368  # ForClim slow-growth stress mortality, a yearly probability (1 % survive 10 yr)
STRESS_P_MEASURED = 0.049  # marano2026 (GMD 19:1121): ForClim's slow-growth death overstates beech mortality 7-8x; 0.368/7.5
STRESS_P_SAPLING = 0.30  # dekker2009 Fig. 3: birch and Douglas fir saplings at 0.15 mm/yr (larch 0.27, Scots pine 0.09)
SAPLING_D = 4.0  # cm: smallest stem in the reserve inventories behind STRESS_P_MEASURED's size range (hulsmann2018)
STRESS_HAZARD = -math.log1p(-STRESS_P)  # the same as a hazard, 0.459 /yr
STRESS_AS = ("probability", "hazard")
STRESS_R = 0.1  # growth reduction factor below which growth counts as slow
SLOW_DD = 0.03  # diameter increment below which growth counts as slow, cm/yr
SLOW_YEARS = 3  # consecutive slow years before the stress hazard applies
LIGHT_K = 4.64  # ForClim light response steepness
COLD_HAZARD = 1.0  # extra hazard when the coldest month is below tcmin_surv; prior
EST_CAP = 0.01  # recruits per m2 per year, shared across taxa; prior (about 8 on a 1/12 ha patch)
SEED_HALF = 1.0  # seeds per m2 at which establishment is 63 % seed-saturated; prior
# Lime's crop as a fraction of a full one (the expected share of years its flowers are fertilised), by the mean daily
# maximum of its flowering months: Pigott & Huntley 1981's 30 degree-hours above 19 C within 3 days, with daily spread
# from HadCET; tools/lime_fertility.py. 0 below 10 C, 1 above 24 C.
# beech-seed-cold-1.md (MASTREE+ V2, CC BY): seed left a 100 m up; gentle France (18 trap sets), steep England (12 mast sites).
# Giant Mountains' 0.4 at the tree line is not used: the entry cliff at gdd_min (720) stands for the tree line.
BEECH_COLD = {"gentle": 0.92, "steep": 0.71}
BEECH_COLD_W0 = 1650.0  # forclim1994 degree days at the coolest English site (Fish Hill, 270 m): Breckland's 2019 (bench weather 1971-2010, 30 m) less 240 m at 0.6 C a 100 m
BEECH_COLD_STEP = 155.0  # forclim1994 degree days in 0.6 C (100 m) on Breckland's weather; the page's 100 is plain day-degrees by its own conversion
LIME_TX = (10, 10.5, 11, 11.5, 12, 12.5, 13, 13.5, 14, 14.5, 15, 15.5, 16, 16.5, 17, 17.5, 18, 18.5, 19, 19.5, 20, 20.5, 21,
           21.5, 22, 22.5, 23, 23.5, 24)
LIME_P = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.001, 0.002, 0.005, 0.010, 0.019, 0.036, 0.063, 0.103, 0.162, 0.242, 0.339, 0.451,
          0.568, 0.681, 0.782, 0.862, 0.920, 0.958, 0.980, 0.991, 0.996, 0.999, 1.000)
GDD_K = 0.0013  # ForClim degree-day response
FLOOD_FULL = 60.0  # flood days a year at which an intolerant taxon takes full flood stress; prior
FLOOD_HAZARD = 0.3  # extra hazard at full flood stress; prior
# wet_rule "limits": niinemets2006tolerance's waterlogging scale defines its classes by days of the growing season
WL_SCORE_DAYS = ((1, 3.0), (2, 10.5), (3, 30.0), (4, 183.0), (5, 365.0))
WET_SEASON = (3, 9)  # April to September, the season of the scale and of dister1983
ROOT_BETA = 0.966  # jackson1996global Table 1: temperate deciduous forest, cumulative root share 1 - beta^(depth cm)
WET_WINTER = 0.25  # weight of an October-March month's drowned roots against a growing-season month's; prior
WET_DAYS = 30.5  # days a month counted as saturated when its mean water depth is within wet_depth
WET_HAZARD = 0.24  # hazard a year at full wet stress: boczon2009 alder under beaver ponds, 81% dead in 7 years; ramp prior
WET_RAMP_DAYS = 183.0  # ramp months: days past a limit to full hazard, one slope for every taxon (alder past its 180 flood days to a flooded year)
# Primary FNR Auwald guide check (roeder2021auwald, FNR Bestell-Nr. 1.146, §4.3 p. 29 & Tabs. 4-5 pp. 33-38; summed flood days/yr):
# U. glabra is absent from FNR (Class 4 90-150 d belongs to U. laevis and U. minor ag.); use its wet_limit_sat(0.26) = 11.0 d
# from niinemets2006tolerance (2.03). Birch averages B. pendula (Class 2: 7-40 d, mid 23.5) and B. pubescens* (Class 3: 15-60 d, mid 37.5).
# Pine* (Class 2), aspen* (Class 3), crab_apple (Class 3) and cherry (Class 1: 2-8 d) take exact class midpoints.
FLOOD_LIM_FNR_CHECKED = {"elm": 11.0, "birch": 30.5, "pine": 23.5, "aspen": 37.5, "crab_apple": 37.5, "cherry": 5.0}
# bugmann1994ecology eq. 3.27 and Tab. 3.13 (from Aber et al. 1979, Pastor & Post 1985): kN1, kN2 by kNTol class
N_K1 = (-0.016, -0.022, -0.016)
N_K2 = (2.245, 30.605, 43.973)  # kg N/ha/yr
N_AVAIL = 100.0  # kg N/ha/yr where the ground gives none: bugmann1994ecology p. 102 assumed it at all sites
BASE_WEIGHT = 0.5  # how far a base-status mismatch cuts establishment (landsim soil_r_weight); prior
BASE_SD = 2.0  # Ellenberg R units (landsim soil_r_sd)


# ---- bindings: traits -> parameters --------------------------------------------------------------


def logistic_rate(h_max, canopy_yr):
    """Logistic height rate so a tree in full light reaches min(15 m, 0.8 h_max) from H0 in
    canopy_yr years: canopy_yr is 'years to a 15 m top height' (landsim taxa)."""
    ht = np.minimum(15.0, 0.8 * h_max)
    return np.log((h_max / H0 - 1) / (h_max / ht - 1)) / canopy_yr


def logistic_height(t, h_max, r, h0=H0):
    """Closed form of dh/dt = r h (1 - h / h_max) from h0."""
    return h_max / (1 + (h_max / h0 - 1) * np.exp(-r * t))


def _diameter_params(tr):
    """Slope coefficients, d_max and kG for each allometry; kG for 'light' and 'taxon' is set at gS = kSMin."""
    h_max, out = tr["h_max"], {"d_max": tr["d_max"]}
    for src, kla in (("", 9.0 - 8.0 * tr["shade_tol"]), ("_tp", tr["kligha"])):
        s_min, s_e1 = slope_coefs(kla)
        out |= {f"s_min{src}": s_min, f"s_e1{src}": s_e1,
                f"kg_g1{src}": kg_g1(h_max, s_min, tr.get("kg_peak_obs")), f"kg_canopy{src}": kg_canopy(h_max, tr["canopy_yr"], s_min),
                f"kg_g1_listed{src}": kg_g1(h_max, s_min, tr.get("kg_peak"))}
    fixed = np.full_like(h_max, ALLOM_S)
    return out | {"kg_g1_fixed": kg_g1(h_max, fixed, tr.get("kg_peak_obs")), "kg_canopy_fixed": kg_canopy(h_max, tr["canopy_yr"], fixed),
                  "kg_g1_listed_fixed": kg_g1(h_max, fixed, tr.get("kg_peak"))}


def bind(tr: dict) -> dict:
    """Derived parameters, (T,) float arrays, from trait arrays."""
    h_max = tr["h_max"]
    r = logistic_rate(h_max, tr["canopy_yr"])
    h_mat = np.minimum(logistic_height(tr["maturity_yr"], h_max, r), 0.9 * h_max)
    d_ref = _dbh_np(0.9 * h_max, h_max)
    return {
        "h_max": h_max,
        "r": r,
        **_diameter_params(tr),
        "h_mat": h_mat,
        "ca_coef": tr["a_adult"] / d_ref**1.5,
        "k_ext": -np.log(tr["cast"]) / LAI_CLOSED,
        "lc": tr["lc"],
        "mort_bg": np.log(100.0) / tr["max_age"],
        "gdd_min": tr["gdd5min_est"],
        "alpha_min": tr["alpha_min"],
        "tcmin_est": tr["tcmin_est"],
        "tcmin_surv": tr["tcmin_surv"],
        "twmin_est": tr["twmin_est"],
        "tw_seed": tr["tw_seed"],
        "wl_tol": tr["wl_tol"],
        "flood_lim": tr["flood_lim"],
        "flood_entry_min": tr.get("flood_entry_min", np.full_like(h_max, np.nan)),
        "sat_lim": tr.get("sat_lim", np.full_like(h_max, np.nan)),
        "root_beta": np.where(np.isnan(tr["root_beta"]), ROOT_BETA, tr["root_beta"]) if "root_beta" in tr else np.full_like(h_max, ROOT_BETA),
        "sat_growth": tr.get("sat_growth", np.full_like(h_max, np.nan)),
        "sat_lim_repeated": tr.get("sat_lim_repeated", np.full_like(h_max, np.nan)),
        "very_poor_esc": tr.get("very_poor_esc", np.full_like(h_max, np.nan)),
        "poor_peat_entry": tr.get("poor_peat_entry", np.full_like(h_max, np.nan)),
        "shade_score": tr.get("shade_score", np.full_like(h_max, np.nan)),
        "ntol": tr["ntol"],
        "seed_m2": tr["seed_m2"],
        "est_max": tr["est_max"],
        "soil_yr": tr["soil_yr"],
        "disp_m": tr["disp_m"],
        "root_depth": tr["root_depth"],
        "ellenberg_r": tr["ellenberg_r"],
        "kdrtol": tr["kdrtol"],
        "kddmin": tr["kddmin"],
        "kddmin94": tr["kddmin94"],
        **{k: tr[k] for k in CANOPY_TRAITS + FIRE_TRAITS + WARM_TRAITS + B94_TRAITS},
    }


OPTIONAL_TRAITS = ("flood_entry_min", "sat_lim", "root_beta", "sat_growth", "sat_lim_repeated", "very_poor_esc", "poor_peat_entry", "shade_score", "kg_peak_obs")  # direct evidence for some taxa; NaN elsewhere
FIRE_TRAITS = ("fire_f", "bark_slope", "bark_0")
WARM_TRAITS = ("tcmax_est",)
B94_TRAITS = ("kla94", "kly94")
EST94_P, EST94_NR, EST94_PATCH = 0.1, 0.006, 833.3  # kEstP, kEstNr, kPatchSize (bugmann1994ecology Tab. 3.12)
CANOPY_TRAITS = ("cpa_a1", "cpa_b1", "cpa_a2", "cpa_b2", "fol_a1max", "fol_a1min", "fol_a2", "fol_c1", "fol_c2",
                 "fol94_a1", "fol94_a2")


BOUND_TRAITS = (
    "h_max",
    "d_max",
    "kligha",
    "shade_tol",
    "canopy_yr",
    "maturity_yr",
    "a_adult",
    "cast",
    "lc",
    "max_age",
    "gdd5min_est",
    "alpha_min",
    "tcmin_est",
    "tcmin_surv",
    "twmin_est",
    "tw_seed",
    "wl_tol",
    "flood_lim",
    "ntol",
    "seed_m2",
    "est_max",
    "soil_yr",
    "disp_m",
    "root_depth",
    "ellenberg_r",
    "kdrtol",
    "kddmin",
    "kddmin94",
) + CANOPY_TRAITS + FIRE_TRAITS + WARM_TRAITS + B94_TRAITS


# ---- allometry -----------------------------------------------------------------------------------


# Diameter as the state (Config.growth_state = "diameter", individuals): ForClim's increment, Bugmann 1996 eq. 1
# p. 2057, with height following by dH = f_h dD (huber2019projections ch. 3 eq. 1, App. S1 eq. 1-5 p. 184).
D_REC = 1.27  # recruit dbh, cm, at H0 (ForClim)
DD_TOP = 4.0  # dbh increment, cm/yr, that diameter classes' substeps are built for
KG_PEAK = (1.0, 2.0)  # optimum peak dbh increment, cm/yr, for h_max below / at least KG_TALL (huber2019projections ch. 3 p. 136)
KG_TALL = 30.0
# Measured in place of the library's value, by Config.yew_measured. female: share of trees that seed (seed_m2 times it);
# kg_peak: peak dbh increment, cm/yr, for kG. thomas2010 (synthesis of thomas2003 Biological Flora): UK yews about 45 %
# female; first viable seed at 30-35 yr in the open (70-120 in dense stands); young rings 0.13-2.54 mm a year.
YEW_MEASURED = {"female": 0.45, "maturity_yr": 30.0, "kg_peak": 0.51}
# ligot2013 Table 1 (review): young-seedling light minimum oak 10 %, beech 2-5 % (library beech lc 0.04 within it);
# worrell1991 (FC Occasional Paper 31): 50-80 acorns/m2 over whole woods in good years (upper bound of the mean);
# pons2007 (jays, Q. ilex/suber): mean caching distance 68.6 m.
# Adult crown area (m2) at d_ref from pretzsch2014 L1 (via huber2019projections ch. 3 Table S4) for the taxa it fits itself;
# tallo2022 (Jucker et al., CC-BY 4.0) agrees within a factor of 1.5 for all but birch, elm and yew.
CROWNS_MEASURED = {"birch": 35.0, "pine": 39.0, "hazel": 16.0, "oak": 81.0, "elm": 77.0, "alder": 36.0, "lime": 84.0,
                   "ash": 77.0, "beech": 96.0, "aspen": 59.0, "yew": 17.0, "rowan": 19.0}
OAK_MEASURED = {"lc": 0.10, "seed_m2": 65.0, "disp_m": 68.6}
BROWSE_H = 2.0  # m: browsers' reach, the default of Config.browse_h; prior (red deer)
KG_RULES = ("g1", "canopy", "g1_listed")  # g1_listed: Table S1's own group per species, else the h_max rule
# huber2019projections ch. 3 App. S1 Table S1 (pp. 176-177): kHMax1 (m) and the peak dbh increment its kG1 assumes
# (* 10 mm/yr ring width -> 2 cm/yr dbh, ** 5 mm -> 1 cm). Oak is Q. robur; willow, juniper, holly and cherry are absent.
HUBER_S1 = {"birch": (30, 2), "pine": (48, 2), "hazel": (15, 1), "oak": (52, 2), "elm": (43, 2), "alder": (40, 2),
            "lime": (40, 2), "ash": (42, 2), "beech": (52, 2), "aspen": (42, 2), "yew": (22, 1), "rowan": (27, 1),
            "sycamore": (40, 2), "hornbeam": (35, 2)}
ALLOMETRIES = ("light", "taxon", "fixed")  # gS from light (eq. 3) | kSMin per taxon | ALLOM_S for all
SIZE_MORT = (0.1, 2.3)  # background probability 0.1 (dbh / d_max)^2.3 (huber2019projections ch. 3 App. S1 eq. 10 p. 186)
# Top height (m) by age for Config.height_growth = "top_height". hamilton1971forest (FC Booklet 34), main crop, each
# species' top British yield class; age is growing seasons since planting (p. 197). jeffers1956: hazel coppice, mean height
# of the dominant shoot per stool by years since cutting (FC Bulletin 27, Table 3).
TOP_HEIGHT_TABLES = {
    "SS12": (tuple(range(20, 76, 5)), (7.3, 10.0, 12.5, 14.9, 17.2, 19.2, 21.0, 22.5, 23.7, 24.8, 25.7, 26.5)),  # Booklet 48 Fig. 10, unthinned YC 12 at 2.0 m
    "SP14": (tuple(range(15, 101, 5)), (8.3, 10.9, 13.2, 15.3, 17.3, 19.1, 20.8, 22.4, 23.8, 25.1, 26.3, 27.3, 28.2, 28.9,
                                         29.6, 30.2, 30.7, 31.1)),  # Table 58, p. 114
    "OAK8": (tuple(range(20, 151, 5)), (10.2, 12.5, 14.6, 16.6, 18.3, 19.9, 21.3, 22.6, 23.8, 24.9, 25.9, 26.7, 27.5, 28.2,
                                         28.8, 29.4, 29.9, 30.4, 30.8, 31.2, 31.6, 31.9, 32.2, 32.5, 32.7, 32.9, 33.1)),  # Table 70, p. 178
    "BE10": (tuple(range(20, 151, 5)), (11.5, 14.3, 17.0, 19.3, 21.3, 23.0, 24.4, 25.7, 26.9, 28.0, 29.0, 29.9, 30.6, 31.4,
                                         32.0, 32.5, 33.0, 33.5, 33.9, 34.3, 34.7, 35.0, 35.3, 35.5, 35.7, 36.0, 36.2)),  # Table 71, p. 182
    "SAB12": (tuple(range(10, 81, 5)), (9.3, 12.3, 15.0, 17.3, 19.2, 20.8, 22.0, 22.9, 23.7, 24.3, 24.9, 25.3, 25.6, 26.0,
                                          26.3)),  # Table 72, p. 186
    "HAZ": ((5, 10, 15, 20, 25), (3.4, 5.2, 6.4, 7.0, 7.3)),
}
# Fitted with the taxon's own h_max held: its table, or the booklet's Appendix V assignment (elm on beech, alder on SAB).
TOP_HEIGHT_OWN = {"spruce": "SS12", "pine": "SP14", "oak": "OAK8", "beech": "BE10", "elm": "BE10", "birch": "SAB12", "ash": "SAB12",
                  "alder": "SAB12", "hazel": "HAZ", "sycamore": "SAB12", "hornbeam": "BE10"}
# Named stand-ins, no table of their own: the shape (b, c) fitted to the table at the h_max given, on their own h_max.
TOP_HEIGHT_STANDIN = {"lime": ("BE10", 40.0), "holly": ("BE10", 40.0), "yew": ("BE10", 40.0), "juniper": ("BE10", 40.0),
                      "aspen": ("SAB12", 35.0), "rowan": ("SAB12", 35.0), "willow": ("SAB12", 35.0)}


# cm: a multi-stemmed shrub's individual is its stool, its diameter the basal-area equivalent of the stool's stems. harmer2004
# (FCIN 56) Table 3: neglected hazel stools at Herriard, 10-21 stems, 157-250 cm2 basal area at 30 cm by month of cut,
# so 14-18 cm equivalent (largest 1029 cm2, 36 cm); stool age not given. Under Config.stool_size diameter growth stops here.
STOOL_D = {"hazel": 17.8}
# Config.stool_life: a hazel is a bush of many stems, its diameter that of all their trunk area together. Several new shoots come up
# each year without cutting (FC Bulletin 27, PDF p. 16; Coppins 2003), so shade takes stems and crown before it takes the bush.
# STOOL_LIFE_D, cm: a bush no smaller than those found alive at 2.6 % light (catoni2015: five, 2.15 m tall, 3.1 m3 of crown, so 1.4 to
# 2.2 m2, at HAZEL_TRUNK_CM2 5.9 to 7.2 cm); shade cuts it no lower. Thinner hazels are young plants under the young's own rules.
# shed: share of trunk, so of crown, lost a year while shade stops it. Dalby 1935-75 (librarian hazel-two-counts-1.md): cover down
# 2.5 % a year (2 to 3), places held down 0.8, so 1.7 a bush (1.2 to 2.2). age: the whole bush dies by ln(100) / age a year. 100: uncut
# stools "perhaps 70 to 100" (harmer2004), over 40 years "rapidly die" (evans1984 p. 83); 600 the trait's prior, 0.77 % a year, the most
# counted at Dalby (0 to 0.8); 1,500 hicks2022. dark: under it the bush dies at the young's rate there, 5 % a year and up (a guess). The
# light at which a bush dies is NOT FOUND: 0.026 is where living ones stood, 0.008 the librarian's reading of Dalby and Vardsatra.
STOOL_LIFE_D = 6.0
STOOL_LIFE = {"low": {"shed": 0.022, "dark": 0.026, "age": 100.0},
              "middle": {"shed": 0.017, "dark": 0.026, "age": 600.0},
              "high": {"shed": 0.012, "dark": 0.008, "age": 1500.0}}


def stool_dark_hz(L, rule, p0, m):
    """Hazard a year that shade kills a whole bush: none in light over its darkest."""
    return jnp.where(L < rule["dark"], -jnp.log1p(-young_shade_p(L, rule["dark"], p0, m)), 0.0)


def stool_shed(d, h, hz):
    """Diameter and height of a bush after it loses 1 - exp(-hz) of its trunk area, no lower than STOOL_LIFE_D; height goes with diameter,
    as the thickest stems go first and crown width runs near to height (pajtik2025)."""
    d1 = jnp.where(hz > 0, jnp.maximum(d * jnp.exp(-hz / 2), jnp.minimum(d, STOOL_LIFE_D)), d)
    return d1, jnp.where(d1 < d, H0 + (h - H0) * (d1 - D_REC) / jnp.maximum(d - D_REC, 1e-9), h)


# Stump and stool sprouting: (share of dying stems that come back, youngest and oldest age at which they do, years).
# Shares: leonardsson2015 (Sweden, 9 years after cutting) live stumps for hazel 0.95, lime 0.85, beech 0.08, birch 0.08;
# the rest cantarello2017 Table 1 (New Forest, after Newton 2013), whose 0/1 shares are assumptions. Ages: cantarello2017;
# lime's not listed, taken to its max_age (assumed). Pine, juniper and yew none; yew disputed (thomas2003 has it sprouting).
# Aspen and elm sucker from the roots, not listed in either source; both have rows in SPROUT_STUMPS.
SPROUT = {"hazel": (0.95, 10, 80), "lime": (0.85, 10, None), "ash": (1.0, 10, 200), "alder": (1.0, 10, 200),
          "oak": (1.0, 10, 400), "birch": (0.08, 10, 120), "beech": (0.08, 10, 300), "holly": (1.0, 10, 300),
          "rowan": (1.0, 10, 100), "willow": (1.0, 10, 70)}
# Measured on cut stumps in standing woods, seen after up to three seasons (librarian, stumps-1.md): birch 0.87 rydberg2000
# (larger trees left; hytonen2019 73-91 % at 10-24 years); aspen 0.24 rydberg2000 (trees left; root suckers not counted);
# lime 320 of 321 and oak by size matula2012; hazel 199 of 200 neglected stools harmer2004. No lower limit was found:
# 5 years, the youngest stands tested (rydberg2000), for all. Beech, ash, alder, holly, rowan, willow and the oldest ages
# as SPROUT. Elm: assumed (1.0, 5, None) pending Greig 1994 (swarm#25) and elm sprouting counts (swarm#51); mature British
# elms killed by Dutch elm disease send up root suckers that grow ~15-20 yr before reinfection (Forest Research; Harwood
# et al. 2011 via swarm#25), while wych elm mainly coppices from stools (sensitivity 0.5..3.0 shoots/stem and upper size cap).
# Oak's share by stump diameter (cm), matula2012 Fig. 1a, times 0.62/0.68 for large trees left standing.
SPROUT_STUMPS = {"hazel": (1.0, 5, 80), "lime": (1.0, 5, None), "ash": (1.0, 5, 200), "alder": (1.0, 5, 200),
                 "oak": (1.0, 5, 400), "birch": (0.87, 5, 120), "beech": (0.08, 5, 300), "holly": (1.0, 5, 300),
                 "rowan": (1.0, 5, 100), "willow": (1.0, 5, 70), "aspen": (0.24, 5, 100), "elm": (1.0, 5, None)}
SPROUT_BY_D = {"oak": ((2.0, 20.0, 40.0, 60.0, 80.0), tuple(round(v * 0.62 / 0.68, 3) for v in (0.85, 0.78, 0.66, 0.50, 0.36)))}
# Whether a death leaves a live stump that can sprout, by cause; all assumed (no source read). Age and cold kill the top
# and leave the root; slow growth means the stool's store is run down; flood kills the roots; the reset stands for
# Huber's kDistP, read as wind throw, which lifts the root plate. A stem killed by browsing is a whole plant that failed
# to regrow (wights' KILL counts dead plants after every shoot was cut, harmer2001), so it leaves none. With top_kill enabled,
# assume four burnt tops in five leave viable roots and half of fallen trees snap (the rest uproot).
# Both are priors. Test against no roots and all roots, before applying cut-stump success by kind and size.
STUMP_LEFT = {"burn": 0.8, "blow": 0.5, "background_max_age": 1.0, "slow_growth_forclim": 0.0, "growth_table": 0.0, "growth_size": 0.0, "slow_growth_stress": 0.0, "shade_young": 0.0, "slow_young": 0.0, "drought_young": 0.0, "cold_dieback": 1.0,
              "elm_disease": 1.0, "ash_dieback": 0.0, "flood_stress": 0.0, "reset": 0.0, "browsed": 0.0}
TOP_HEIGHT_CAP = 2.0  # cm/yr at R = 1, KG_PEAK's tall-group value: under top_height a cap on diameter growth for every taxon,
# flat below the diameter where Huber's increment form peaks and following that form above it, so it binds near h_max, where
# the height curve would carry D without bound


def fit_top_height(ages, heights, h_max):
    """(b, c) of h = h_max (1 - exp(-b t))^c by least squares, h_max held: a log grid, then a finer one around its best."""
    t, h = np.asarray(ages, float), np.asarray(heights, float)
    lb, lc = (np.log(1e-3), np.log(0.5)), (np.log(0.3), np.log(8.0))
    for _ in range(3):
        B, C = np.meshgrid(np.exp(np.linspace(*lb, 200)), np.exp(np.linspace(*lc, 200)), indexing="ij")
        sse = ((h_max * (1 - np.exp(-B[..., None] * t)) ** C[..., None] - h) ** 2).sum(-1)
        i = np.unravel_index(np.argmin(sse), sse.shape)
        b, c = B[i], C[i]
        wb, wc = (lb[1] - lb[0]) / 20, (lc[1] - lc[0]) / 20
        lb, lc = (np.log(b) - wb, np.log(b) + wb), (np.log(c) - wc, np.log(c) + wc)
    return float(b), float(c)


def top_height_params(taxa, h_max, hazel_lag=0.0):
    """(b, c) per taxon for the top-height rule. hazel_lag: seasons a plant from seed trails coppice regrowth, applied by
    fitting hazel's curve to the coppice heights at their ages plus the lag."""
    out = []
    for t, hm in zip(taxa, np.asarray(h_max, float)):
        if t in TOP_HEIGHT_OWN:
            ages, hs = TOP_HEIGHT_TABLES[TOP_HEIGHT_OWN[t]]
            if TOP_HEIGHT_OWN[t] == "HAZ":
                ages = tuple(a + hazel_lag for a in ages)
            out.append(fit_top_height(ages, hs, hm))
        elif t in TOP_HEIGHT_STANDIN:
            src, ref = TOP_HEIGHT_STANDIN[t]
            out.append(fit_top_height(*TOP_HEIGHT_TABLES[src], ref))
        else:
            raise KeyError(f"no top-height curve for {t}")
    return np.array(out).T


def grow_top_height_np(h_max, b, c, g_s, kg_cap, d_cap, years):
    """D per year from (D_REC, H0) under top_height in full light at R = 1, cap included; (years, T)."""
    d, h, ds = np.full_like(h_max, D_REC), np.full_like(h_max, H0), []
    for _ in range(years):
        fh = g_s * (1 - (h - H0) / (h_max - H0))
        u = np.clip(np.maximum(h, H0) / h_max, 1e-9, 1.0) ** (1 / c)
        lead = np.where(u < 1, c * b * np.maximum(h, H0) * (1 - u) / np.maximum(u, 1e-9), 0.0) / np.maximum(fh, 1e-6)
        cap = np.where(d < d_cap, TOP_HEIGHT_CAP, np.maximum(kg_cap * d * (1 - h / h_max) / (200 * h + 100 * fh * d), 0.0))
        dd = np.minimum(lead, cap)
        d, h = d + dd, np.minimum(h + fh * dd, h_max)
        ds.append(d)
    return np.array(ds)


def top_height_dh(h, h_max, b, c):
    """m/yr at height h on h = h_max (1 - exp(-b t))^c, written in h alone: c b h (1 - u) / u, u = (h / h_max)^(1/c)."""
    u = jnp.clip(jnp.maximum(h, H0) / h_max, 1e-9, 1.0) ** (1 / c)
    return jnp.where(u < 1, c * b * jnp.maximum(h, H0) * (1 - u) / jnp.maximum(u, 1e-9), 0.0)


def slope_coefs(kla):
    """kSMin, kE1 in m/cm from the light class 1..9 (huber2019projections App. S1 eq. 4-5; cm/cm / 100)."""
    return (1.3 * kla + 39.5) / 100.0, (14.0 * kla + 13.0) / 100.0


def f_h(h, h_max, g_s):
    """dH/dD, m/cm: gS (1 - (H - H0) / (h_max - H0))."""
    return g_s * (1 - (h - H0) / (h_max - H0))


def dbh_increment(d, h, h_max, fh, kg, R):
    """cm/yr: kG D (1 - H / h_max) / (2 H + f_h D) R, with H and f_h in cm."""
    return jnp.maximum(kg * d * (1 - h / h_max) / (200 * h + 100 * fh * d), 0.0) * R


def _grow_np(h_max, kg, g_s, years):
    """Yearly steps from (D_REC, H0) in full light at R = 1; returns (D, H) per year, (years, T)."""
    d, h, ds, hs = np.full_like(h_max, D_REC), np.full_like(h_max, H0), [], []
    for _ in range(years):
        fh = g_s * (1 - (h - H0) / (h_max - H0))
        dd = np.maximum(kg * d * (1 - h / h_max) / (200 * h + 100 * fh * d), 0.0)
        d, h = d + dd, np.minimum(h + fh * dd, h_max)
        ds.append(d)
        hs.append(h)
    return np.array(ds), np.array(hs)


def kg_g1(h_max, g_s, peak=None):
    """kG whose optimum peak increment is KG_PEAK by height group: the maximum over D of the rate at kG = 1 along the
    constant-gS height curve from (D_REC, H0), H = H0 + (h_max - H0)(1 - exp(-gS (D - D_REC) / (h_max - H0)))."""
    by_h = KG_PEAK[1] * (h_max >= KG_TALL) + KG_PEAK[0] * (h_max < KG_TALL)
    peak = by_h if peak is None else np.where(np.isfinite(peak), peak, by_h)
    d = np.linspace(D_REC, 600.0, 60000)[:, None]
    h = H0 + (h_max - H0) * -np.expm1(-g_s * (d - D_REC) / (h_max - H0))
    fh = g_s * (1 - (h - H0) / (h_max - H0))
    return peak / (d * (1 - h / h_max) / (200 * h + 100 * fh * d)).max(0)


# Open-grown pace: White 1998 (FC Information Note 12) Table 1a, good site, open grown, sheltered: (age at the first mature ring,
# ring width mm), rings even through that core time, so diameter 2 x ring x age. Pine is Pinus nigra's, a stand-in.
WHITE_OPEN = {"oak": (80, 4.0), "beech": (70, 5.0), "ash": (50, 5.0), "lime": (80, 5.0), "sycamore": (80, 6.0), "pine": (70, 5.0)}
WHITE_OPEN_AS = 0.62  # kinds White leaves out: oak's open kG over its Huber kG under split (british15 oak, 209.6 / 338.2), a guess


# Crowding on thickness: Kuehne 2013 (librarian's young-heights-1.md), oak planted 1,020 to 30,780 a ha, unthinned, 24 years: the
# leading trees' thickness against room a plant, slope of log on log over the eight rings (ash, the check, gives 0.136).
CROWD_K = 0.14
ROOM_STEMS = 1020.0  # stems a ha from which a stand's leaders keep the yield table's height (split_room): Kuehne 2013, the same leaders' height from 1,020 to 30,780 a ha; under it, linear to the open-grown curve, a guess


# Seedling stage, seed to H0 (Config.seedling_stage). Classes of 0.1 m. Years to H0 in the open at R = 1: pine 8.0, Hagglund 1974's
# self-sown pine at site index 30 (Swedish model, via the forester R port); birch 3, read between Aosaar 2016 (self-sown silver
# birch 6.6 m at 8 yr, rich old farmland, seeds-to-saplings-1.md) and Willoughby 2007 (planted, 32 to 306 cm in 5 yr); rowan as
# birch, a guess. Height growth even with height. Shade: share of open height growth by light, pine Gaudio 2011 and birch Wright
# 1998 (sapling-growth-by-light-1.md), rowan as pine ("relatively shade tolerant, particularly during the seedling stage", Raspe
# 2000), a guess. Deaths: SEEDLING_DEATH a year for each share of the open pace lost (wights' prior, unsourced), so a stage
# stretched from T to T' years loses SEEDLING_DEATH (T' - T).
SEEDLING_EDGES = tuple(round(0.1 * i, 1) for i in range(14))
SEEDLING_YEARS = {"pine": 8.0, "birch": 3.0, "rowan": 3.0}  # the "lowland" end
# The "hill" end, birch and rowan: about 1 m at 16 years on poor open ground at 400-600 m (Kirkton, Crianlarich, planted birch,
# mean 1.04 m at 12-22 years, 390-600 m, Holland 2021, sheep inside in some years so perhaps too slow; Iceland, sown downy birch on
# poor windy heath, 106 cm at 16 years, Riege & Sigurgeirsson 2018), over R 0.74 (weald's, Rannoch at 500 m) to years at R = 1:
# 16 x 0.74 x 1.3 = 15.4. Rowan as birch, a guess. Pine: Hagglund 1974 self-sown at site index 17.3 (Booklet 34's poorest Scots
# pine, YC 4, top height 17.3 m at 100 years), 12.0 years, over R 0.75 (weald's pine, Rannoch at 500 m): 9.0. Lapland's self-sown
# pine near the timberline, 50 cm at 10 years with reindeer and cold, is slower: a floor, not used. NOTHING JUDGES EITHER END.
SEEDLING_YEARS_HILL = {"pine": 9.0, "birch": 15.4, "rowan": 15.4}
# Every other kind, lowland end: oak 6 years seed to 1.3 m in the open (oak-by-age-3.md); ash 10 and beech 11 in openings
# (Suserup, ash-coming-up-1.md), in partial shade so perhaps slow. GUESSES by like kind: willow, aspen, alder, cherry, crab apple
# as birch; hazel as oak; elm, lime, sycamore as ash; holly, hornbeam as beech; juniper and yew as pine x 1.5 (slower); spruce as
# pine. Willow and aspen also come from root suckers and stools, which grow faster: not built. Hill end: lowland x the like kind's
# hill over lowland, birch's (15.4 / 3) for broadleaves, pine's (9 / 8) for conifers.
_SD_HELD = {"oak": 6.0, "ash": 10.0, "beech": 11.0}
_SD_AS = {"willow": "birch", "aspen": "birch", "alder": "birch", "cherry": "birch", "crab_apple": "birch", "hazel": "oak",
          "elm": "ash", "lime": "ash", "sycamore": "ash", "holly": "beech", "hornbeam": "beech", "spruce": "pine"}
_SD_SLOW = {"juniper": 1.5, "yew": 1.5}  # x pine
_CONIFER = ("pine", "spruce", "juniper", "yew")
for _t in (*_SD_HELD, *_SD_AS, *_SD_SLOW):
    _y = _SD_HELD.get(_t) or (SEEDLING_YEARS[_SD_AS[_t]] if _t in _SD_AS and _SD_AS[_t] in SEEDLING_YEARS else None)
    _y = _y or (_SD_HELD[_SD_AS[_t]] if _t in _SD_AS else SEEDLING_YEARS["pine"] * _SD_SLOW[_t])
    SEEDLING_YEARS[_t] = _y
    _ratio = SEEDLING_YEARS_HILL["pine"] / SEEDLING_YEARS["pine"] if _t in _CONIFER else SEEDLING_YEARS_HILL["birch"] / SEEDLING_YEARS["birch"]
    SEEDLING_YEARS_HILL[_t] = round(_y * _ratio, 2)
SEEDLING_LIGHTS = (0.0, 0.05, 0.1, 0.2, 0.5, 1.0)
SEEDLING_SHADE = {"pine": (0.0, 0.27, 0.36, 0.49, 0.74, 1.0), "birch": (0.0, 0.17, 0.34, 0.57, 0.86, 1.0)}
# Shade, guesses by tolerance: the tolerant (rowan, Raspe 2000; beech, holly, yew, hornbeam, hazel, elm, lime, ash, sycamore,
# spruce) on pine's curve, which keeps more growth in deep shade; the light-demanders (oak, willow, aspen, alder, juniper, cherry,
# crab apple) on birch's.
SEEDLING_SHADE_AS = {t: "pine" for t in ("rowan", "beech", "holly", "yew", "hornbeam", "hazel", "elm", "lime", "ash", "sycamore", "spruce")} | \
    {t: "birch" for t in ("oak", "willow", "aspen", "alder", "juniper", "cherry", "crab_apple")}
PINE_COUNT_YEARS = 4  # prior: interpret Debain 2007 as survivors after four annual losses
SEEDLING_DEATH = 0.1  # welch2019, Glen Derry: at most 0.19 a year on wet browsed ground (6 of about 58 read by eye, followed 2003-2014)
# Pine's pace by height (Config.seedling_pace), a share of its even pace in each 0.1 m class: Rao 2017, Mar Lodge, medians of 319
# marked wild pines where nothing was bitten, read off figures by eye (via wights), cm gained a year at a height: 3.5 at about 12 cm
# (fenced, 2006-07), 2.2 at 22, 2.5 at 24, 4.5 at 26, 7.6 at 31, 6.5 at 38, 5.8 at 45; over weald's hill pace there (R about 0.69,
# 9.9 cm a year): 0.25 under 0.2 m (2.5 of 9.9), 0.44 from 0.2 to 0.3 (the 2.5 and 4.5 together), 0.62 from 0.3 to 0.5 (6.15 of
# 9.9). Nothing is told past 0.5 m: hold keeps 0.62 there, open goes back to the even pace. Years to H0 at R 1, hill end: 18.3 (hold),
# 14.9 (open), against 9.0 even.
SEEDLING_PACE_PINE = {"hold": (0.25, 0.25, 0.44, 0.62, 0.62) + (0.62,) * 8, "open": (0.25, 0.25, 0.44, 0.62, 0.62) + (1.0,) * 8}


def seedling_shade(light, table):
    """Share of open height growth at floor light, piecewise linear through SEEDLING_LIGHTS; table (..., T, 6)."""
    x = jnp.clip(light, 0.0, 1.0)[..., None]
    xs = jnp.asarray(SEEDLING_LIGHTS)
    lo, hi = xs[:-1], xs[1:]
    w = jnp.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return table[..., 0] + (w * (table[..., 1:] - table[..., :-1])).sum(-1)


def seedling_step(sdl, dh, lost):
    """A year of seedlings in height classes (..., S): survivors of `lost` move up dh / class width classes (split between
    the two classes either side). Returns the classes and what passed H0."""
    S = sdl.shape[-1]
    k = dh / (SEEDLING_EDGES[1] - SEEDLING_EDGES[0])
    m = jnp.floor(k)
    phi = k - m
    i = jnp.arange(S)
    a = jnp.minimum(i + m, S).astype(jnp.int32)
    b = jnp.minimum(i + m + 1, S).astype(jnp.int32)
    s = sdl * jnp.clip(1 - lost, 0.0, 1.0)
    moved = (jax.nn.one_hot(a, S + 1, dtype=sdl.dtype) * (s * (1 - phi))[..., None]
             + jax.nn.one_hot(b, S + 1, dtype=sdl.dtype) * (s * phi)[..., None]).sum(-2)
    return moved[..., :S], moved[..., S]


def seedling_lives(years, pace, death):
    """(T,) share of entering seedlings that pass H0 at the open pace, losing `death` a year; 1 for kinds without a stage.
    years (T,), pace (T, S): seedling_step's own classes, solved for all that ever leave."""
    out = np.ones(len(years))
    S = len(SEEDLING_EDGES) - 1
    for t, (y, pc) in enumerate(zip(years, pace)):
        if not np.isfinite(y):
            continue
        k = H0 / y * pc / (SEEDLING_EDGES[1] - SEEDLING_EDGES[0])
        lives = np.zeros(S + 1)
        lives[S] = 1.0
        for i in range(S - 1, -1, -1):  # upwards only, so solved from the top class down
            m = int(np.floor(k[i]))
            phi = k[i] - m
            up = {min(i + m, S): 1 - phi}
            up[min(i + m + 1, S)] = up.get(min(i + m + 1, S), 0.0) + phi
            stay = up.pop(i, 0.0)
            lives[i] = (1 - death) * sum(w * lives[j] for j, w in up.items()) / (1 - (1 - death) * stay)
        out[t] = lives[0]
    return out


def h_open(d, h_max, g_s):
    """m: the open-grown height at diameter d on the constant-gS curve from (D_REC, H0); split's diameter pace reads this, not the
    stem's own height, so thickening slows with the tree's thickness and not with a height the table carried near h_max."""
    span = h_max - H0
    return H0 + span * -jnp.expm1(-g_s * (jnp.maximum(d, D_REC) - D_REC) / span)


def white_core(t):
    """(core age, yr; diameter at it, cm: 2 rings of mm a year)."""
    age, ring = WHITE_OPEN[t]
    return age, 0.2 * age * ring


def kg_open(h_max, g_s, b, c, age, d_target):
    """kG under height_growth split whose lone tree at R = 1, its diameter pace reading h_open, is d_target cm thick after `age`
    years: bisection, the increment being linear in kG. b and c are unused (kept for the call)."""
    def d_at(kg):
        d = D_REC
        for _ in range(int(age)):
            h = H0 + (h_max - H0) * -np.expm1(-g_s * (d - D_REC) / (h_max - H0))
            fh = g_s * (1 - (h - H0) / (h_max - H0))
            d = d + max(kg * d * (1 - h / h_max) / (200 * h + 100 * fh * d), 0.0)
        return d
    lo, hi = 1e-3, 1e3
    for _ in range(80):
        mid = (lo * hi) ** 0.5
        lo, hi = (mid, hi) if d_at(mid) < d_target else (lo, mid)
    return (lo * hi) ** 0.5


def d_at_peak(h_max, g_s):
    """cm: the diameter at which the increment form peaks along the constant-gS curve from (D_REC, H0)."""
    d = np.linspace(D_REC, 600.0, 60000)[:, None]
    h = H0 + (h_max - H0) * -np.expm1(-g_s * (d - D_REC) / (h_max - H0))
    fh = g_s * (1 - (h - H0) / (h_max - H0))
    return d[(d * (1 - h / h_max) / (200 * h + 100 * fh * d)).argmax(0), 0]


def kg_canopy(h_max, canopy_yr, g_s):
    """kG under which a tree in full light reaches min(15 m, 0.8 h_max) in canopy_yr years."""
    ht = np.minimum(15.0, 0.8 * h_max)
    lo, hi = np.full_like(h_max, 1.0), np.full_like(h_max, 1e5)
    for _ in range(60):
        kg = np.sqrt(lo * hi)
        _, hs = _grow_np(h_max, kg, g_s, int(np.ceil(canopy_yr.max())))
        reached = (hs >= ht).any(0) & ((hs >= ht).argmax(0) + 1 <= canopy_yr)
        lo, hi = np.where(reached, lo, kg), np.where(reached, kg, hi)
    return hi


def _dbh_np(h, h_max):
    x = np.clip((h - H0) / (h_max - H0), 0.0, X_MAX)
    return -(h_max - H0) / ALLOM_S * np.log1p(-x)


def dbh(h, h_max):
    """cm, from the ForClim height-diameter curve inverted, capped at X_MAX of h_max."""
    x = jnp.clip((h - H0) / (h_max - H0), 0.0, X_MAX)
    return -(h_max - H0) / ALLOM_S * jnp.log1p(-x) + 0.5 * (h > 0)


def stem_dbh(h, p):
    """dbh plus a planted stem's measured excess d0 (individuals), cm."""
    return dbh(h, p["h_max"]) + p.get("d0", 0.0)


# Scots pine dbh increment, cm/yr, by dbh: Fish et al. 2010 Fig. 5 p. 326 read by eye (+-2 cm; trees under 200 yr to
# 42 cm, then trees over 250 yr); Adams et al. 2009 eq. 3, Table 1 with no competition. Diagnostics only.
FISH2010_EDGES = (18.0, 30.0, 42.0)
FISH2010_DD = (0.36, 0.24, 0.15, 0.12)
ADAMS2009 = (0.1308, 0.03158)
DBH_GROWTH = ("allometric", "past_cap", "fish2010", "adams2009")


def dd_at_cap(R, p):
    """Diameter increment at X_MAX, cm/yr: r h (h_max - H0) / (ALLOM_S h_max) R, the allometric rate where it stops."""
    h_cap = H0 + X_MAX * (p["h_max"] - H0)
    return p["r"] * h_cap * (p["h_max"] - H0) / (ALLOM_S * p["h_max"]) * R


def dd_published(d, how):
    if how == "fish2010":
        return jnp.asarray(FISH2010_DD)[jnp.searchsorted(jnp.asarray(FISH2010_EDGES), d, side="right")]
    a, b = ADAMS2009
    return jnp.maximum(d * (a - b * jnp.log(jnp.maximum(d, 1.0))), 0.0)


# Crown by trunk, counted (Tallo, Jucker et al. 2022, Europe, its shut and Wytham trees left out; the librarian's fits to the trees,
# reports/canopy-crown-at-dbh.csv; reviewer crowns-by-kind-1.md): m2 = exp(a) d^b, d cm at 1.3 m, from the smallest counted trunk
# d_lo, carried down at today's 1.5. Oak: the two oaks pooled; birch: silver; lime: large-leaved (small-leaved fits badly); elm: 44
# trees nearly all one place, lime's line beside it (crown_elm); ash: 387 trees nearly all one place and thin under 15 cm, Hemery's
# open-grown British ash beside it (crown_ash); alder 18 trees; yew 49 trees, through its two points (10 and 20 cm). Hazel, a whole stool:
# trunk at 1.3 m / 19 cm2 a m2 (Pajtik's 30 bushes at the base, taken to 1.3 m by shape; reviewer hazel-bench-2.md; ends 11 and 27).
CROWN_COUNTED = {"beech": (-0.1196, 1.1510, 5.0), "oak": (-1.3929, 1.4607, 8.1), "birch": (-0.9829, 1.3688, 4.0),
                 "elm": (1.4564, 0.6776, 7.6), "lime": (-2.0348, 1.6204, 10.9), "aspen": (-0.9606, 1.2808, 5.0),
                 "ash": (-3.2217, 1.8448, 10.5), "alder": (-0.6224, 1.1846, 5.5), "pine": (-1.9040, 1.4844, 5.8),
                 "yew": (0.6955, 0.9021, 5.0), "hornbeam": (-0.4423, 1.4302, 8.0), "sycamore": (0.7098, 0.7792, 7.0),
                 "rowan": (1.2543, 0.3976, 5.0)}
CROWN_ASH_HEMERY = (-2.2438, 1.6946, 10.0)  # hemery2005 open-grown British ash, fitted by weald on its points at 10-60 cm
HAZEL_TRUNK_CM2 = 19.0
# Young oaks of 1.3 m a year by m2 of oak crown, frozen before their judges (reviewer young-oak-marks.md) are opened: two ends, no
# middle. Counted: 0.002 (young-ruler-1, two storm woods, one parent oak at Halliku). By seeds: 0.065 (13 acorns a m2 of crown over
# 200 a young oak, librarian young-oaks-and-jays-1.md; the seed route's own number, so never beside it). 0.13 once, on the bench.
# young of 1.3 m a year per m2 of ripe crown in the open, low and high ends (young-ruler-1.csv): pine Debain 2007 (Causse Mejean,
# parents counted); birch Harmer 1999 Foxenhole (low) and Holmstrom 2016 Halland (high, every plot); oak, hazel, beech their own ends
# GUESSES, parents not told (Halliku, crown near a guess; young-ruler-1 section 3's row ends; aspen ONE tree): a count without its seed
# trees is no share per crown, so these move together with young_end and none may decide a result alone
# Oak: the two storm woods where oak led before, Labbra and the French gaps (experiments/oak_number.yaml), off the others' ruler since
# 1 January 2027; its middle was chosen after both counts were seen. Before: 0.0012 | 0.002 | 0.0028, kept by name in YOUNG_OAK_ENDS
YOUNG_BY_SEED = {"pine": (0.083, 0.43), "birch": (0.19, 1.4), "oak": (0.0016, 0.015), "hazel": (0.042, 0.29), "beech": (0.16, 0.52),
                 "elm": (0.0083, 0.17), "alder": (0.075, 1.5), "ash": (0.026, 0.52), "willow": (0.0082, 0.19), "aspen": (0.00014, 0.019)}
YOUNG_PARENTS_UNTOLD = ("elm", "alder", "ash", "willow", "aspen")
# no count. Berry kinds, bird-sown: hazel's (nuts carried by jays), at its LOW end at both ends, a guess. The rest by seed size, by eye
YOUNG_BY_SEED_AS = {"rowan": "hazel", "juniper": "hazel", "holly": "hazel", "yew": "hazel", "lime": "beech", "spruce": "pine"}
YOUNG_LOW_ONLY = ("rowan", "juniper", "holly", "yew")
# every kind but oak at the middle of one ruler (young-ruler-1.csv, section 1), so that ratios between them hold; the two ends above mix rows'
# middles with their tops. The main case in boxes (run.boxes YOUNG_MAIN). Lime, juniper, holly and yew NONE, A GUESS there. Not on the page: rowan stays as at both ends, spruce as pine
YOUNG_MIDDLE = {"pine": 0.19, "birch": 0.38, "oak": 0.0046, "hazel": 0.11, "beech": 0.3, "elm": 0.036, "alder": 0.33, "ash": 0.11, "willow": 0.04,
                "aspen": 0.0023, "lime": 0.05, "juniper": 0.05, "holly": 0.05, "yew": 0.05, "rowan": 0.042, "spruce": 0.19}


# ground plants' est on the ground each kind's count came from, a guess by likeness, no ground layer run there: pine grazed grass
# (Causse Mejean, as open hill grass), birch bare fill and trenched clearfell, oak, hazel and beech cleared storm ground
ENTRY_GROUND_REF = {"pine": 0.6, "birch": 1.0, "oak": 1.0, "hazel": 1.0, "beech": 1.0}  # Halliku's kinds 1.0 (storm ground), as are any not named


def entry_ground_ref(names):
    return np.array([ENTRY_GROUND_REF.get(t, ENTRY_GROUND_REF.get(YOUNG_BY_SEED_AS.get(t, ""), 1.0)) for t in names], float)


def young_by_seed(names, end):
    i = 0 if end == "middle" else ("low", "high").index(end)
    out = {t: YOUNG_MIDDLE[t] for t in names if t in YOUNG_MIDDLE} if end == "middle" else {t: YOUNG_BY_SEED[t if t in YOUNG_BY_SEED else YOUNG_BY_SEED_AS.get(t, "")][0 if t in YOUNG_LOW_ONLY else i]
           for t in names if t in YOUNG_BY_SEED or t in YOUNG_BY_SEED_AS}
    if missing := [t for t in names if t not in out]:
        raise ValueError(f"young_by_seed: no count or borrowing for {missing}")
    return out


# old_*: the preset's own three before 1 January 2027; a run of that time is made again with them (old_oak)
YOUNG_OAK_ENDS = {"counted": 0.002, "by_seeds": 0.065, "bench_high": 0.13, "old_low": 0.0012, "old_middle": 0.002, "old_high": 0.0028}


def old_oak(end, names, cfg=()):
    """The setting that puts oak's young back to the preset's number before 1 January 2027 at this end; nothing in a wood without oak, or where cfg names oak's number."""
    named = "young_oak" in cfg or "oak" in dict(dict(cfg).get("young_m2", ()))
    return {"young_oak": f"old_{end}"} if "oak" in names and not named else {}


CROWN_CROWDED = 0.45  # crowded and unthinned against all standings, counted for beech alone (Pretzsch, 636 trees)


def crown_counted_params(names, end, hazel_cm2=HAZEL_TRUNK_CM2, elm="own", ash="own"):
    """(T,) a, b, d_lo, scale and on for crowns 'counted' | 'crowded'; uncounted kinds off (today's); elm on its own line or lime's,
    ash on its own or Hemery's."""
    a, b, lo, sc, on = [], [], [], [], []
    for t in names:
        if t == "hazel":
            row = (float(np.log(np.pi / 4 / hazel_cm2)), 2.0, 0.0, 1.0)
        elif t == "ash" and ash == "hemery":
            row = (*CROWN_ASH_HEMERY, CROWN_CROWDED if end == "crowded" else 1.0)
        elif t in CROWN_COUNTED:
            row = (*CROWN_COUNTED["lime" if t == "elm" and elm == "lime" else t], CROWN_CROWDED if end == "crowded" else 1.0)
        else:
            row = (0.0, 0.0, 0.0, 1.0)  # unread: off
        a.append(row[0])
        b.append(row[1])
        lo.append(row[2])
        sc.append(row[3])
        on.append(float(t == "hazel" or t in CROWN_COUNTED))
    return {k: np.array(v, float) for k, v in zip(("ca_a", "ca_b", "ca_lo", "ca_scale", "ca_on"), (a, b, lo, sc, on))}


def crown_area(h, p):
    d = stem_dbh(h, p)
    today = p["ca_coef"] * d * jnp.sqrt(d)
    if "ca_on" not in p:
        return today
    lo = jnp.maximum(p["ca_lo"], 1e-9)
    r = jnp.minimum(d / lo, 1.0)
    line = jnp.exp(p["ca_a"]) * jnp.maximum(d, lo) ** p["ca_b"] * (r * jnp.sqrt(r))
    return jnp.where(p["ca_on"] > 0, p["ca_scale"] * line, today)


DISTURBANCES = ("reset", "none", "fire", "storm", "storm+fire", "storm+reset")  # storm+reset: gales by gust, and whole stands cleared at reset_besides_wind for all else
# Crown length as a share of height: Thonicke et al. 2010 Table 1 gives 1/3 for every woody PFT but tropical
# raingreen (1/10), with no reference, so this stays an assumption (range 0.25-0.5 in the records). Used for
# fire scorch and as the gales crown depth.
CROWN_FRAC = 1 / 3
FIRE_CURVES = ("ryan1988", "ryan_amman1994")
# Ryan & Reinhardt 1988 (Can. J. For. Res. 18:1291-1297), Table 4, model 1, as printed: P = 1/(1+exp(-1.466 +
# 1.910 BT - 0.1775 BT^2 - 0.000541 CK^2)), BT bark in cm, CK percent of crown volume killed, fitted on seven western
# North American conifers. Here sigmoid(-(b0 + b1 B + b2 B^2 + b3 s^2)) with s a fraction. The inch version in
# Reinhardt & Ryan 1988 (Fire Mgmt Notes 49(4) p. 31) differs by up to 1.2 %.
RR = (-1.466, 1.91, -0.1775, -5.41)
# Ryan & Amman 1994 eq. 1, the authors' revision: the bark quadratic above turns up for thick
# bark, so it is replaced by an exponential that saturates. In weald's form,
# sigmoid(-(c0 + c1 (1 - exp(-c2 B)) + c3 s^2)), B in cm and s a fraction (c3 = -0.000535 x 100^2).
RA = (-1.941, 6.316, 0.3937, -5.35)

# Storms: a year's strongest gust (m/s, 10 m, open ground) fells trees above a start gust (Quine et al. 1995, FC Bulletin
# 114 p. 13: damage likely above 30 m/s, widespread above 40). The start may rise with the place's 50-year gust
# (storm_adapt; the bulletin's "adaptive growth of trees", p. 14, gives no number).
STORM_START = 30.0
STORM_SPAN = 10.0
STORM_P = 0.05  # share of fully exposed stems felled at start + span; prior
STORM_REF50 = 37.8  # 50-year gust, central England: log-interpolated from 35 m/s at 20 yr and 40 at 100 (p. 13)
STORM_H = (5.0, 20.0)  # stems shorter than the first height are sheltered; taller than the second fully exposed; prior


def storm_fall(h, gust, gust_50=None, adapt=0.0):
    """Chance a stem falls this year: STORM_P ((g - 30) / STORM_SPAN)^2 for the judged gust g = gust 30 / start, drag
    going with speed squared; start = 30 (gust_50 / STORM_REF50)^adapt, floored at 30; times the height share."""
    start = STORM_START
    if gust_50 is not None and adapt:
        start = jnp.maximum(STORM_START * (gust_50 / STORM_REF50) ** adapt, STORM_START)
    x = jnp.maximum(gust * STORM_START / start - STORM_START, 0.0) / STORM_SPAN
    lo, hi = STORM_H
    return jnp.minimum(STORM_P * x**2, 1.0) * jnp.clip((h - lo) / (hi - lo), 0.0, 1.0)


# Storm rule "lift": the gust's turning moment goes as gust^2 x height above the neighbours; a stem falls when it beats a
# critical moment spread lognormally between stems. Shape only from Carron Valley 1968 (FC Bulletin 45, Table 10: crop area
# windthrown by height, both soils averaged, classes to 12 m), at its gust (Table 1: 79 kn mean, gust ratio 1.4-1.5, p. 4).
STORM_LIFT_GUST = 55.0  # m/s; 50-61 by the bulletin's numbers
STORM_LIFT_H50 = 9.55  # m above the neighbours, half felled at STORM_LIFT_GUST
STORM_LIFT_SIGMA = 0.345  # in log moment


# Anchorage: critical turning moment per kg of green stem, N m/kg (Nicoll et al. 2006, Can. J. For. Res. 36, Table 5,
# rooting 40-80 cm). Soil groups: A freely draining mineral, B gleyed mineral, C peaty mineral, D deep peat (Table 1).
CREG_SOIL = {"A": 1.0, "B": 110.6 / 162.0, "C": 126.0 / 162.0, "D": 156.7 / 162.0}  # Sitka spruce, the one species on all four
CREG_A = {"pine": 146.4, "spruce": 162.0}  # Scots pine, 71 trees at 5 sites; Sitka spruce on soil A; no broadleaf was pulled
CREG_BROADLEAF = 150.0  # assumed: within the conifers' 105-198 on soil A
CREG_REF = (110.6 + 126.0) / 2  # Carron's crop: Sitka spruce on gley and peaty gley, 40-80 cm


def creg(taxon, soil="A"):
    """Anchorage relative to the lift rule's Carron crop."""
    return CREG_A.get(taxon, CREG_BROADLEAF) * CREG_SOIL[soil] / CREG_REF


def storm_fall_lift(h, gust, h_nb=0.0, creg=1.0):
    """Chance a stem falls in a gust (m/s, 10 m, open ground), by its height above the neighbours' canopy and its anchorage
    relative to Carron's crop (`creg`), which divides the moment."""
    he = jnp.maximum(h - h_nb, 1e-3)
    z = (jnp.log(he) + 2 * jnp.log(jnp.maximum(gust, 1e-3) / STORM_LIFT_GUST) - jnp.log(creg) - math.log(STORM_LIFT_H50)) / STORM_LIFT_SIGMA
    return jax.scipy.stats.norm.cdf(z)


# Storm rule "gales": the turning moment of ForestGALES 2.5 (technical appendix, Eqs. 5-12; secondhand for Gardiner et al.
# 2000 and Raupach 1994, with the halved frontal area in gamma from fgr's gammasolved_fun.R, "corrected by SH Sep 2017")
# against Nicoll's anchorage (Creg x stem weight). Stand trees take the stand form, wind as the hourly mean at 10 m;
# open-grown trees take direct drag on the crown in the gust.
VON_KARMAN, AIR = 0.4, 1.226
RAUPACH = dict(cd1=7.5, cs=0.003, cr=0.3, cw=2.0, lam_max=0.6)
DRAG_CN = {"pine": (3.07, 0.75), "spruce": (2.35, 0.51)}  # CD = C u^-n, u held to 10-25 m/s; broadleaves take pine's (assumed)
# Prior from the lower end of Lai (1955). Scale C before calculating stand roughness.
WINTER_DRAG = {
    "pine": 1.0, "spruce": 1.0, "juniper": 1.0, "holly": 1.0, "yew": 1.0,
    "birch": 0.5, "rowan": 0.5, "aspen": 0.5, "willow": 0.5, "alder": 0.5,
    "oak": 0.5, "hazel": 0.5, "ash": 0.5, "elm": 0.5, "lime": 0.5, "beech": 0.5,
}
F_CW = 1.1  # extra moment of the leaning crown's weight; assumed
STEM_FORM = 0.45  # stem volume / (dbh basal area x height); assumed, 0.35-0.55
GREEN_DENSITY = 900.0  # kg/m3; ForestGALES 2.5 p. 52: typically 850-1000
GALES_SIGMA = 0.25  # spread of anchorage between trees in log; nicoll2006anchorage Fig. 3 read by eye, 0.2-0.35
OPEN_Z0 = 0.03  # m, roughness of open grassland; assumed
GUST_MEAN = 1.7  # gust / hourly mean wind; FC Bulletin 87 p. 5: 1.6-1.8 in the 1987 storm
GALES_H_MIN = 2.0  # m; shorter stems are not felled; assumed


def _drag_curve(taxon):
    """A named curve for single-species checks, or per-slot (C, n) arrays in mixed stands."""
    if isinstance(taxon, str):
        return DRAG_CN.get(taxon, DRAG_CN["pine"])
    return taxon


def _drag(u, taxon="pine"):
    c, n = _drag_curve(taxon)
    return c * _drag_pow(jnp.clip(u, 10.0, 25.0), n)


# -log((1 - exp(-q)) / q) on q in [0, sqrt(cd1 lam_max)] as q (c1 + c2 q + ... + c5 q^4), least squares on 200,000 points;
# largest error 2.8e-7 in the log (3.7e-7 in float32), against float32's 6e-8
PHI_POLY = (0.4999963343143463, -0.041642624884843826, -5.401294765761122e-05, 0.0004025411035399884, -2.719239637372084e-05)


def _drag_pow(u, n):
    """u ** -n; for n 3/4 as one reciprocal square root."""
    if isinstance(n, float):
        return jax.lax.rsqrt(u * jnp.sqrt(u)) if n == 0.75 else u**-n
    return jnp.where(n == 0.75, jax.lax.rsqrt(u * jnp.sqrt(u)), u**-n)


def _interior_gust(ratio):
    """Peak / mean moment in fgr's roughness model, nine heights in, no upwind gap."""
    x = jnp.clip(ratio, 0.075, 0.45)
    peak = 2.7193 * x - 0.061 + (0.9701 - 1.273 * x) * (1.1127 * x + 0.0311) ** 9
    mean = 0.68 * x - 0.0385 + (0.4785 - 0.68 * x) * (1.7239 * x + 0.0316) ** 9
    return peak / mean


PULSE_PERIOD = 3.6  # s, effective period fitted on the two build storms
PINE_HOLD = 0.72  # first damage / ultimate moment, Latvian pine
PULSE_HEIGHTS = 0.63  # fitted with PINE_HOLD on the two open storms


def sway_period(h, dbh_cm):
    """Effective seconds for a one-height pulse, Moore eq. 2.7 scaled by travel length."""
    return 1 / (PULSE_HEIGHTS * (0.0766 + 3.1219 * dbh_cm / h**2))


def _pulse_gust(h, spacing, u10, base, period):
    """Treat the interior peak as a rectangular load lasting one height of travel.

    For an undamped oscillator the step response is 1 - cos(w t). Subtract
    the delayed step at release to get a free amplitude 2 sin(pi t / T).
    After half a cycle the first maximum has already occurred. Keep the
    equation 6 base as a floor for short pulses. At zero wind M is zero.
    """
    half = 1 / 2
    cycles = h / jnp.maximum(period * u10, h / half)
    return jnp.maximum(base, _interior_gust(spacing / h) * 2 * jnp.sin(math.pi * cycles))


def stand_moment(h, spacing, crown_breadth, crown_depth, u10, taxon="pine", *, drag_scale=1.0, interior=False, period=None, sway=None):
    """Largest turning moment, N m, on a stand tree in an hourly mean wind u10 (m/s, 10 m above the zero plane, as
    ForestGALES gives it). Where the canopy top stands over d + 10 m (tall stands, h - d > 10) the wind is read at the
    canopy top, so the log profile is never taken inside the canopy, nor at or under z0. Raupach's z0 and d written so
    the logs and exps cancel: psi = log((h - d) / z0), phi = (h - d) / h, log(phi) by PHI_POLY within the loop.
    Pulse periods are fixed inputs in seconds, scalar or one per class.
    Alternatively sway supplies (diameter in cm, pine or spruce mask) from live stems."""
    r = RAUPACH
    c, n = _drag_curve(taxon)
    a = crown_breadth * crown_depth * (c * drag_scale) / spacing**2  # lambda = min(a u^-n, lam_max), as _drag
    c0 = math.log(r["cw"]) - 1 + 1 / r["cw"]
    top = math.log(10.0) - jnp.log(h)
    u = u10
    for _ in range(4):  # porosity depends on the wind, the wind on the roughness
        lam = jnp.minimum(a * _drag_pow(jnp.clip(u, 10.0, 25.0), n), r["lam_max"])
        q = jnp.sqrt(r["cd1"] * lam)
        nlphi = q * (PHI_POLY[0] + q * (PHI_POLY[1] + q * (PHI_POLY[2] + q * (PHI_POLY[3] + q * PHI_POLY[4]))))  # -log(phi)
        # lam is ForestGALES's doubled frontal area (Lambda = 2 lambda); Raupach's u*/uh uses lambda = lam / 2 (fgr gammasolved_fun.R, corrected by SH Sep 2017)
        psi = VON_KARMAN * jax.lax.rsqrt(r["cs"] + r["cr"] * lam / 2) - c0
        ref = jnp.maximum(top + nlphi, 0.0) + psi  # log(max(10, h - d) / z0)
        u = u10 * psi / ref
    d = h * (1 + jnp.expm1(-q) / q)
    # Eq. 6 at the edge term's base (x = 0), gfadj 1; a ratio of maximum to mean moment, so never under 1
    gust = _interior_gust(spacing / h) if interior else jnp.maximum(1.0611 * jnp.log(spacing / h) + 4.2, 1.0)
    if sway is not None:
        if interior or period is not None:
            raise ValueError("sway replaces interior and fixed period")
        dbh_cm, conifer = sway
        period = jnp.where(conifer, sway_period(h, dbh_cm), PULSE_PERIOD)
    elif period is not None:
        if interior or np.any(np.asarray(period) <= 0):
            raise ValueError("pulse needs a positive period and replaces interior")
    if period is not None:
        gust = _pulse_gust(h, spacing, u10, gust, period)
    return F_CW * d * AIR * gust * (spacing * VON_KARMAN * u10 / ref) ** 2


EDGE_START = 0.71
EDGE_RESET = 0.84
EDGE_ROWS = 10
WOOD_WIND = 0.59
HOUR_PEAK = 1.28
PINE_PULL = 3.589


def edge_loads(h, spacing, breadth, depth, wind, cap, curve, anchor):
    """Interior and newly exposed log loads relative to resistance. Wind is the station hourly mean."""
    x = jnp.clip(spacing / h, 0.075, 0.45)
    base = 2.7193 * x - 0.061
    extra = 0.9701 - 1.273 * x
    peak = base + extra * (1.1127 * x + 0.0311) ** 5
    mean = 0.68 * x - 0.0385 + (0.4785 - 0.68 * x) * (1.7239 * x + 0.0316) ** 5
    moment = stand_moment(h, spacing, breadth, depth, wind * WOOD_WIND, curve)
    # Replace the base gust factor. Tunnel peaks already include sway and crown weight.
    scale = moment * HOUR_PEAK / (mean * jnp.maximum(1.0611 * jnp.log(spacing / h) + 4.2, 1.0))
    return tuple(jnp.log(jnp.minimum(scale * factor, cap) / (F_CW * anchor)) for factor in (peak, base + extra))


def edge_fall(inside, edge, shift, residual):
    """Mean loss down a file of like stems, conditional on the stand's log load shift."""
    a = jax.scipy.stats.norm.cdf((inside + shift) / residual)
    b = jax.scipy.stats.norm.cdf((edge + shift) / residual)
    p = a + EDGE_START * (b - a)
    total = p
    for _ in range(1, EDGE_ROWS):
        p = a + EDGE_RESET * p * (b - a)
        total = total + p
    return total / EDGE_ROWS


def open_moment(h, crown_breadth, crown_depth, gust, taxon="pine", *, drag_scale=1.0):
    """Turning moment, N m, of a gust (m/s, 10 m, open ground) on a lone tree's rhomboid crown at its centre."""
    zc = h - crown_depth / 2
    u = gust * jnp.log(zc / OPEN_Z0) / math.log(10.0 / OPEN_Z0)
    return F_CW * 0.5 * AIR * (_drag(u, taxon) * drag_scale) * (crown_breadth * crown_depth / 2) * u**2 * zc


def anchorage(h, dbh_cm, creg_nm_kg):
    """Critical turning moment, N m: Creg x green stem weight."""
    return creg_nm_kg * GREEN_DENSITY * STEM_FORM * math.pi / 4 * (dbh_cm / 100) ** 2 * h


def _canopy_cap():
    r = RAUPACH
    q = math.sqrt(r["cd1"] * r["lam_max"])
    d = 1 - (1 - math.exp(-q)) / q
    return d, (1 - d) * math.exp(-VON_KARMAN / math.sqrt(r["cs"] + r["cr"] * r["lam_max"] / 2) + math.log(r["cw"]) - 1 + 1 / r["cw"])


def shelter(h, h_nb):
    """Share of the wind speed a crown of height h meets under neighbours of canopy height h_nb: the log profile over a
    closed canopy (Raupach at its cap), 0 below d + z0, 1 at or above the neighbours."""
    d, z0 = _canopy_cap()
    nb = jnp.maximum(h_nb, 1e-3)
    s = jnp.log(jnp.maximum((h - d * nb) / (z0 * nb), 1.0)) / math.log((1 - d) / z0)
    return jnp.where(h >= h_nb, 1.0, jnp.clip(s, 0.0, 1.0))


def gales_fall(moment, anchor):
    return jax.scipy.stats.norm.cdf(jnp.log(moment / anchor) / GALES_SIGMA)


def disturbance_fates(lost, cause, mode, shoots_per_stump):
    """Expected returning plants, whole deaths and shoots, by kind and pre-event size.

    Apply to probabilities or realised stem losses. Only snapped trees retain roots in wind.
    A viable stump that fails to sprout counts as a whole death. With a multi-shoot override,
    assume every viable stump returns once and count its extra shoots separately.
    """
    share = {"off": 0.0, "split": STUMP_LEFT[cause], "all": 1.0}[mode]
    viable = lost * share
    shoots = viable * shoots_per_stump
    returning = jnp.minimum(viable, shoots)
    return returning, lost - returning, shoots


def fire_death(h, p, kw, curve="ryan1988"):
    """Chance that a tree loses its top in a fire of intensity kw (kW/m) that reaches it: SPITFIRE scorch height
    F kw^0.667 (Thonicke et al. 2010 eq. 16) against a cylindrical crown (eq. 17; the scorched length
    share stands for the crown-volume share Ryan & Reinhardt fitted), bark from dbh (eq. 21), then the
    1988 logistic (RR, bark capped where its quadratic turns up) or its Ryan & Amman 1994 revision (RA)."""
    crown = CROWN_FRAC * h
    scorched = jnp.clip((p["fire_f"] * kw**0.667 - h + crown) / jnp.maximum(crown, 1e-9), 0.0, 1.0)
    bark = p["bark_slope"] * stem_dbh(h, p) + p["bark_0"]
    if curve == "ryan_amman1994":
        c0, c1, c2, c3 = RA
        logit = -(c0 + c1 * (1 - jnp.exp(-c2 * bark)) + c3 * scorched**2)
    elif curve != "ryan1988":
        raise ValueError(f"unknown fire curve {curve!r}")
    else:
        b0, b1, b2, b3 = RR
        bark = jnp.minimum(bark, b1 / (-2 * b2))  # the 1988 quadratic turns up beyond its vertex
        logit = -(b0 + b1 * bark + b2 * bark**2 + b3 * scorched**2)
    return jax.nn.sigmoid(logit) * (kw > 0)


def crown_projection(h, p, which):
    """Pretzsch 2014 crown projection area, m2: exp(a) dbh^b (huber2019projections ch. 3 Table S4), L1 or L2."""
    return jnp.minimum(jnp.exp(p[f"cpa_a{which}"]) * stem_dbh(h, p) ** p[f"cpa_b{which}"], CPA_MAX)


def foliage_area(h, p, ka1, ka2):
    """ForClim double-sided leaf area of one tree, m2: kC2 kA1 dbh^kA2 (bugmann1994ecology eqs. 3.20-3.21; kC1
    cancels)."""
    return p["fol_c2"] * ka1 * stem_dbh(h, p) ** ka2


# A many-stemmed stool's leaf read from its crown (pajtik2025 via librarian leaf-area-1.md; 30 hazel stools, 1-17 m2 of crown):
# dry leaf kg = 1.050 exp(-1.411 + 1.160 ln crown); per m2 of crown held at its 17 m2 value beyond. Times leaf_crown (m2 a kg,
# one-sided) and 2 for double-sided, as foliage_area.
STOOL = (1.050, -1.411, 1.160, 17.0)


# One-sided leaf by breast-height thickness of stand-grown trees, m2 = C exp(a) d^b (forrester2017 Table A.5 via librarian
# leaf-area-1.md), for kinds with their own row there. LEAF_STEM_OFF: a line is mended when weald's is more than a third
# away at 10 or 20 cm (within or at the edge of the sizes measured); others, and kinds without a row, keep ForClim's.
LEAF_STEM = {"birch": (-1.5663, 1.8857, 1.169), "pine": (-2.0650, 1.7460, 1.010), "oak": (-1.7839, 2.1375, 0.966),
             "aspen": (-1.7415, 1.9479, 1.016), "alder": (-1.8163, 1.7622, 0.973)}
LEAF_STEM_OFF = 1 / 3


# The same table's pine row with stand trunk area in it (eq. 4, N 518; swarm #7): one-sided leaf m2 = C exp(a + s B) d^b, B in m2/ha
# of all kinds. LEAF_STAND_HELD: B is held within these ends, m2/ha; the whole line by default.
LEAF_STAND = {"pine": (-0.9469, 1.8664, 1.0326, -0.0536)}
LEAF_STAND_HELD = (0.0, float("inf"))


# Table A.5 eq. 6, projected needle area in m2 = C exp(a) d^b N^s.
LEAF_DENSITY = {"pine": (-3.8863, 1.9074, 1.0350, 0.1812)}


def density_weight(d, full_cm):
    """Share of one stem in the density predictor, by basal area up to full_cm."""
    return jnp.clip(d / full_cm, 0.0, 1.0) ** 2


def leaf_density_factor(slope, n, area):
    """N^s for each tree, counting live stems of all kinds per hectare within its patch."""
    total = n.sum(tuple(range(area.ndim, n.ndim)), keepdims=True)
    ground = area.reshape(total.shape)
    # Empty stands have no leaf to scale. Keep the power defined there too.
    density = total * 1e4 / jnp.where(ground > 0, ground, 1.0)
    return jnp.where(total > 0, density, 1.0) ** slope


def leaf_stand_factor(slope, h, n, p, area):
    """exp(s B) for each element, B the trunk area of its stand in m2/ha held within LEAF_STAND_HELD."""
    x = n * basal_area(h, p)
    ba = x.sum(tuple(range(area.ndim, x.ndim)), keepdims=True) / jnp.maximum(area.reshape(area.shape + (1,) * (x.ndim - area.ndim)), 1e-9) * 1e4
    return jnp.exp(slope * jnp.clip(ba, *LEAF_STAND_HELD))


def leaf_stem_mends(names, c2, a1, a2):
    """(taxon, was at 10 and 20 cm, is) for the kinds whose line is off; their (fol94_a1, fol94_a2) so foliage_area gives
    twice Forrester's one-sided leaf."""
    out = {}
    for t, c, x, y in zip(names, c2, a1, a2):
        if t not in LEAF_STEM:
            continue
        a, b, C = LEAF_STEM[t]
        was = [c * x * d**y / 2 for d in (10.0, 20.0)]
        meas = [C * np.exp(a) * d**b for d in (10.0, 20.0)]
        if any(abs(w / m - 1) > LEAF_STEM_OFF for w, m in zip(was, meas)):
            out[t] = (2 * C * np.exp(a) / c, b, was, meas)
    return out


# A stand's stem wood from the light it catches (librarian stand-growth-light-1.md): g of stem wood a MJ of usable light
# (400-700 nm) caught, and the wood density that note used to reach it, so volume is what was measured. Pine's yearly light;
# beech's a growing season's, taken as GB_SEASON of the year's. Conifers borrow pine, broadleaves beech.
GB_EPS = {"conifer": (0.35, 420.0, 1.0), "broadleaf": (0.6, 580.0, None)}  # g/MJ, kg/m3, share of the year's light counted
GB_CONIFERS = ("pine", "juniper", "yew")
GB_SEASON = 0.78  # April-September's share of the year's sunshine over Britain's land (15.25 x 183 / 9.84 x 365)
GB_FORM = 0.5  # stem volume over basal area x height, assumed
GB_PAR = 0.5  # usable light over all sunshine (the note: halve for all sunlight)
GB_SCALE = 1.4  # light use times this, all kinds: fitted under today's entry (closed-stand-today), at the range's top, 0.6-1.4
GB_FALL = 0.9  # light use falls by this times h/h_max: fitted (closed-stand-today), range 0-1.2 (the source's falls read on h/h_max: pine near 0.6, beech near 1.2)
RSDS = 9.84  # MJ/m2/day, yearly mean sunshine on Britain's land where the ground gives none (CHELSA 1981-2010, 5 % either way)


def budget_eps(names):
    """m3 of stem a MJ of usable light caught in the year, per taxon."""
    out = []
    for t in names:
        g, rho, share = GB_EPS["conifer" if t in GB_CONIFERS else "broadleaf"]
        out.append(g / 1000 / rho * (GB_SEASON if share is None else share))
    return np.array(out)


def light_budget(h, n, g, L, p, frac_ndim, floor, area, rsds, dd=None, leaf=None):
    """Scale each element's height growth so its stem wood stays within its share of the stand's caught light: the stand's
    caught usable light (1 - floor) shared by leaf in light (n x leaf x L); s = min(1, share x eps / potential wood). dd: the
    stem's own diameter gain where it grows by diameter, else read from the height gain g. leaf: each element's leaf area
    supplied by Model._budget where it varies with shade or stand, otherwise the 1994 leaf."""
    stand = lambda x: x.sum(tuple(range(frac_ndim, x.ndim)), keepdims=True)  # noqa: E731
    lead = lambda x: x.reshape(x.shape + (1,) * (h.ndim - x.ndim))  # noqa: E731
    d0 = stem_dbh(h, p)
    d1 = stem_dbh(h + g, p) if dd is None else d0 + dd
    pot = n * GB_FORM * jnp.pi / 40000 * (d1 ** 2 * (h + g) - d0 ** 2 * h)  # m3 of stem a year
    w = n * (leaf_area(h, p, p["fol94_a1"], p["fol94_a2"]) if leaf is None else leaf) * L
    caught = lead(GB_PAR * rsds * 365.0 * (1 - floor) * area) * w / jnp.maximum(stand(w), 1e-12)  # MJ
    eps = p["gb_eps"] * p.get("gb_scale", GB_SCALE) * jnp.clip(1 - p.get("gb_fall", GB_FALL) * h / p["h_max"], 0.0, 1.0)
    s = jnp.clip(caught * eps / jnp.maximum(pot, 1e-15), 0.0, 1.0)
    return jnp.where(n > 0, s, 1.0)  # an empty slot's 0 x inf would carry NaN into the cause split


def leaf_area(h, p, ka1, ka2):
    """foliage_area, or for a stool (p leaf_crown > 0) its leaf by crown."""
    a, b, c, cmax = STOOL
    ca = crown_area(h, p)
    cl = jnp.clip(ca, 1e-9, cmax)
    stool = 2 * p["leaf_crown"] * a * jnp.exp(b + c * jnp.log(cl)) * ca / cl
    return jnp.where(p["leaf_crown"] > 0, stool, foliage_area(h, p, ka1, ka2))


def basal_area(h, p):
    return jnp.pi * (stem_dbh(h, p) / 200.0) ** 2


# Saplings' growth as a share of open growth at 5 / 10 / 20 / 50 % light (librarian, sapling-growth-by-light-1.md): (row, shares,
# light counted as open). Height, length and for-its-size rows set k, since weald's curve scales height growth at a given size;
# ring rows only widen the range. Shade score from niinemets2006tolerance Appendix A.
SAPLING_LIGHT = {
    "birch": (1.94, [("ring", (5, 11, 22, 55), 1.0, False), ("leader", (17, 34, 57, 86), 1.0, True)]),  # paper birch, wright1998
    "aspen": (2.22, [("ring", (7, 15, 29, 63), 1.0, False), ("leader", (17, 35, 58, 86), 1.0, True)]),  # American aspen, wright1998
    "pine": (1.67, [("diameter", (17, 26, 39, 66), 1.0, False), ("height", (27, 36, 49, 74), 1.0, True)]),  # gaudio2011
    "ash": (2.66, [("ring", (12, 16, 27, 81), 0.6, False), ("length", (23, 29, 42, 89), 0.6, True)]),  # petritan2009
    "oak": (2.59, [("tallest", (46, 66, 91, 100), 1.0, True), ("overtopped", (37, 49, 72, 98), 1.0, True),  # ligot2013
                   ("downy, for its size", (35, 53, 72, 91), 1.0, True)]),  # kunstler2005
    "sycamore": (3.73, [("ring", (21, 27, 43, 91), 0.6, False), ("length", (18, 25, 41, 92), 0.6, True)]),  # petritan2009
    "beech": (4.56, [("ring", (20, 33, 63, 99), 0.6, False), ("length", (24, 34, 58, 97), 0.6, True),  # petritan2009
                     ("for its size", (81, 90, 95, 99), 1.0, True), ("height", (56, 82, 98, 100), 1.0, True),  # kunstler2005, ligot2013
                     ("height for its size", (57, 73, 92, 100), 1.0, True)]),  # stancioiu2006
}
SAPLING_L = (0.05, 0.10, 0.20, 0.50)
K_MAX = 20.0  # k searched up to here: by 20 the curve is a straight line over 5-50 %
K_STEPS = 4000


def _k_fit(shares, open_l):
    ks = np.exp(np.linspace(np.log(1e-3), np.log(K_MAX), K_STEPS))
    curve = lambda x: x * (1 + ks) / (x + ks)  # noqa: E731
    rel = curve(np.asarray(SAPLING_L)[:, None]) / curve(min(open_l, 1.0))  # on full light's ruler, as k is used
    sse = ((np.minimum(rel, 1.0) - np.asarray(shares)[:, None] / 100) ** 2).sum(0)
    return float(ks[np.argmin(sse)])


def _k_sets():
    out = {}
    for t, (score, rows) in SAPLING_LIGHT.items():
        k = [_k_fit(y, o) for _, y, o, _ in rows]
        use = [kk for kk, (*_, h) in zip(k, rows) if h]
        out[t] = (score, {"fit": float(np.exp(np.mean(np.log(use)))), "low": min(k), "high": max(k)})
    return out


K_LIGHT = _k_sets()


# Saplings about 2 m tall in eastern European woods (evstigneev2018 Table 1; via librarian light-by-tree-1.md): lowest light
# where barely living plants were found, %.
LOWEST_LIGHT = {"pine": 13.9, "birch": 9.6, "aspen": 6.6, "willow": 6.4, "oak": 4.5, "hornbeam": 1.5, "ash": 0.9, "lime": 0.8, "elm": 0.7}
SCORE_BAND = 1.0  # a kind without a curve of its own spans the fitted trees within one shade-score band of it


# Young trees' darkest living light, share of open light, at 0.8, 2 and 6 m (evstigneev2018 Table 1; via librarian
# light-by-tree-1.md, secondhand), with the shade scores the line through them is read on (niinemets2006tolerance)
YOUNG_H = (0.8, 2.0, 6.0)
YOUNG_L0 = {"pine": (0.110, 0.139, 0.343), "birch": (0.045, 0.096, 0.230), "willow": (0.028, 0.064, 0.139),
            "aspen": (0.043, 0.066, 0.179), "oak": (0.026, 0.045, 0.104), "ash": (0.005, 0.009, 0.042),
            "elm": (0.006, 0.007, 0.011), "lime": (0.007, 0.008, 0.010), "hornbeam": (0.015, 0.015, 0.018)}
YOUNG_SCORE = {"pine": 1.67, "birch": 1.94, "willow": 2.16, "aspen": 2.22, "oak": 2.59, "ash": 2.66, "elm": 3.53,
               "lime": 4.18, "hornbeam": 3.97}
YOUNG_D = (3.0, 5.0)  # cm: wholly young below, wholly grown above, linear between (the reviewer's fade)
EST_MAX_INTOLERANT = 0.2  # LPJ-GUESS's shade-intolerant class's est_max (europe.ins group shade_intolerant)
YOUNG_ENTRY_H = 1.3  # m: a young tree is set down, and enters, at this height
YOUNG_SLOW_D = 4.0  # cm: the slow-year count changes rule here, where STRESS_P_SAPLING gives way to stress_p
# counted height growth at the lowest light, 2 m tall (evstigneev2018 via the librarian, secondhand), m/yr
YOUNG_DH_LOW = {"elm": 0.15, "ash": 0.08}
# young_k "low": elm's k giving YOUNG_DH_LOW at its darkest light, 2 m, by the model's own step (ash's today's k passes)
YOUNG_K_LOW = {"elm": 0.090}


def young_l0_table(names, scores, lent="with_ash", hazel=None, hazel_seed=None):
    """(T, 3) darkest living light at YOUNG_H. Counted kinds their own; hazel its given end at every height, or hazel_seed at
    the lowest and its end above (two lights: a seedling needs about oak's light, a grown bush holds on in the dark); the rest
    on a straight line of log light on shade score through the counted (with or without ash), scores past lime's held there."""
    pool = [k for k in YOUNG_L0 if lent == "with_ash" or k != "ash"]
    x = np.array([YOUNG_SCORE[k] for k in pool])
    out = []
    for t, sc in zip(names, scores):
        if t in YOUNG_L0:
            out.append(YOUNG_L0[t])
        elif t == "hazel":
            if hazel is None:
                raise ValueError("young_light counted: hazel has no count; name its end in young_hazel_l0 (0.008 or 0.026)")
            out.append((hazel,) * 3 if hazel_seed is None else (hazel_seed, hazel, hazel))
        else:
            row = []
            for j in range(3):
                b, a = np.polyfit(x, np.log([YOUNG_L0[k][j] for k in pool]), 1)
                row.append(float(np.exp(a + b * min(float(sc), YOUNG_SCORE["lime"]))))
            out.append(tuple(row))
    return np.array(out, float)


def young_l0_at(h, a, b, c):
    """Darkest living light at height h, log-interpolated through a, b, c at YOUNG_H, flat outside."""
    h0, h1, h2 = YOUNG_H
    la, lb, lc = jnp.log(a), jnp.log(b), jnp.log(c)
    t1 = jnp.clip((h - h0) / (h1 - h0), 0, 1)
    t2 = jnp.clip((h - h1) / (h2 - h1), 0, 1)
    return jnp.exp(jnp.where(h < h1, la + t1 * (lb - la), lb + t2 * (lc - lb)))


def young_weight(d):
    """1 for a young stem, 0 for a grown one, linear between YOUNG_D."""
    lo, hi = YOUNG_D
    return jnp.clip((hi - d) / (hi - lo), 0.0, 1.0)


def young_shade_p(L, l0, p0, m):
    """Chance a year a young stem dies of shade: p0 at its darkest living light l0, straight on log light to nought at
    the lesser of m x l0 and full light, running on below l0 to 0.9 at most."""
    top = jnp.log(jnp.minimum(m * l0, 1.0) / l0)
    return jnp.clip(p0 * (1 - jnp.log(jnp.maximum(L, 1e-9) / l0) / jnp.where(top > 0, top, 1.0)), 0.0, 0.9) * (L < jnp.minimum(m * l0, 1.0))


def _nearest(t, table, among):
    pool = [a for a in among if a in table]
    return min(pool, key=lambda a: abs(table[a] - table[t])) if t in table and pool else None


def k_light_of(names, scores, which="fit"):
    """k for each taxon. A fitted tree: its own fit (rows_low, rows_high: the least and most over its rows). Any other: fit
    takes the fitted tree nearest in shade score; low and high the least and most k of the fitted trees within SCORE_BAND."""
    out = []
    for t, s_ in zip(names, scores):
        if t in K_LIGHT:
            out.append(K_LIGHT[t][1]["low" if which == "rows_low" else "high" if which == "rows_high" else "fit"])
            continue
        end = "low" if which == "rows_low" else "high" if which == "rows_high" else which
        near = [K_LIGHT[a][1]["fit"] for a in K_LIGHT if abs(K_LIGHT[a][0] - s_) <= SCORE_BAND]
        nearest = K_LIGHT[min(K_LIGHT, key=lambda a: abs(K_LIGHT[a][0] - s_))][1]["fit"]
        out.append({"fit": nearest, "low": min(near, default=nearest), "high": max(near, default=nearest)}[end])
    return np.array(out)


def light_response_94(L, kla):
    """ForClim's growth light factor, bugmann1994ecology eqs. 3.22-3.24: the shade-tolerant and -intolerant curves
    (zero at 0.05 and 0.08) mixed by kLa 1..9."""
    g1 = 1 - jnp.exp(-4.64 * (L - 0.05))
    g9 = 2.24 * (1 - jnp.exp(-1.136 * (L - 0.08)))
    return jnp.maximum(g1 + (kla - 1) * (g9 - g1) / 8, 0.0)


# Low edges of the light bands of the shade-tolerance score (niinemets2006tolerance via janse2007, p. 1253): 1 needs
# over 50 % of open light, 2 25-50, 3 10-25, 4 5-10, 5 2-5
SCORE_LIGHT = ((1.0, 2.0, 3.0, 4.0, 5.0), (0.50, 0.25, 0.10, 0.05, 0.02))


def score_bar(score):
    """Floor light at which a taxon enters: the low edge of its score's band, log-linear between band edges."""
    xs, ys = SCORE_LIGHT
    return jnp.exp(jnp.interp(score, jnp.asarray(xs), jnp.log(jnp.asarray(ys))))


def est_threshold(p):
    """Floor light below which no sapling enters: est_bar where set (est_light score), else ForClim's kLy class."""
    if "est_bar" in p:
        return p["est_bar"]
    kly = p["kly94"]
    return jnp.where(kly < 5, 0.025 * (kly - 1), 0.1 * kly - 0.4)


def forclim94_recruits(floor_L, est_ok, p):
    """ForClim 1994 establishment per m2 and year, per taxon (eqs. 3.2-3.7): a sapling year with chance kEstP and
    on average (n + 1) / 2 saplings, n = kEstNr x kPatchSize, when floor light reaches the kLy threshold. No shared
    cap; seed is never limiting; browsing is left to the ground."""
    thres = est_threshold(p)
    n = jnp.floor(EST94_NR * EST94_PATCH + 0.5)
    return EST94_P * (n + 1) / 2 / EST94_PATCH * (floor_L >= thres) * est_ok


# huber2019projections ch. 3 App. S1 pp. 179-181, Figs. S3-S4: alternative establishment (option E3)
KTRMAX = 30000.0  # trees/ha with dbh >= 0.77 cm, a standing ceiling (Brang et al. 2015 storm areas, 10-20 yr)
DROUGHT_HALF, DROUGHT_N = 0.75, 4.0  # graded drought: half at ForClim's own half point (sqrt(1 - 0.75) = 0.5); n a prior
HUBER_DR = (0.1, 0.5)  # site drought index: no cut at 0.1, full cut at 0.5
HUBER_DD = 1225.0  # site degree days above which warmth does not cut the total
HUBER_EF_RAMP = {"dr": 0.08, "wit": 1.0, "dd": 256.0, "light": 0.5}  # continuous flags: one class from the threshold


def huber_flags(env, p, full, dtype):
    """Continuous establishment flags without light, and the site's drought index and degree days, (..., C, T)."""
    r = HUBER_EF_RAMP
    b = lambda x: jnp.broadcast_to(x, full).astype(dtype)  # noqa: E731
    smef = jnp.clip((env["moisture"] - p["alpha_min"]) / r["dr"], 0, 1)
    wtef = jnp.clip((env["t_cold"] - p["tcmin_est"]) / r["wit"], 0, 1)
    if "t_cold_year" in env:
        wtef = jnp.minimum(wtef, jnp.clip((p["tcmax_est"] - env["t_cold_year"]) / r["wit"], 0, 1))
    ddef = jnp.clip((env["gdd5"] - p["gdd_min"]) / r["dd"], 0, 1)
    return {"ef_huber": b(jnp.minimum(jnp.minimum(smef, wtef), ddef)), "dr_site": b(1 - env["moisture"]),
            "dd_site": b(env["gdd5"])}


def huber_recruits(floor, drv, p, area, standing, seed_sat, u_event, u_count, whole=True, weighted=False):
    """Saplings per stand and taxon this year, (..., C, T). One event a year with chance EST94_P; the room is
    KTRMAX on the stand's area, cut by the site's drought and degree days and by the best listed taxon's weakest
    continuous flag (option b2), less the stems standing; the count is uniform in [1, room] (its mean when not
    whole). Only taxa with seed arriving are listed. Shares are equal among them (c1), or when weighted by seed_sat,
    whose maximum then also scales the total."""
    thres = est_threshold(p)
    fl = floor[..., None]
    listed = drv["est_ok"] * (fl >= thres) * (seed_sat > 0)
    ef = jnp.minimum(drv["ef_huber"], jnp.clip((fl - thres) / HUBER_EF_RAMP["light"], 0, 1)) * listed
    lo, hi = HUBER_DR
    dr = drv["dr_site"].mean(-1)
    site = (1 - jnp.clip((dr - lo) / (hi - lo), 0, 1)) * jnp.clip(drv["dd_site"].mean(-1) / HUBER_DD, 0, 1)
    w = listed * seed_sat if weighted else listed
    total_w = w.sum(-1)
    scale = w.max(-1) if weighted else 1.0
    room = jnp.maximum(KTRMAX * area / 1e4 * site * ef.max(-1) * scale - standing, 0.0)
    if whole:
        n = (u_event < EST94_P) * (room >= 1) * (1 + u_count * (room - 1))
    else:
        n = EST94_P * (room >= 1) * (1 + room) / 2
    return n[..., None] * w / jnp.maximum(total_w, 1e-30)[..., None]


def light_response(L, lc):
    """0 at the compensation point lc, 1 in full light (ForClim form, landsim light_response)."""
    return jnp.clip((1 - jnp.exp(-LIGHT_K * (L - lc))) / (1 - jnp.exp(-LIGHT_K * (1 - lc))), 0.0, 1.0)


# Light inside a stand (Config.light_spots). SPOT_KEEP: weald's own thinned floor loses half its gain in light in 11 years
# (experiments/dark_floor.yaml), so a spot goes with itself 11 years on at 0.5.
SPOT_KEEP = 0.5 ** (1 / 11)
SPOT_N = 64  # equal parts of the floor the entry door is averaged over


def spot_light(L, g, c):
    """Light at a spot of gamma draw g (shape 1/c, mean 1/c) where the stand has L: its mean over the spots is L, for
    E exp(-s g) = (1 + s)^(-1/c). Nought stays nought and full light full."""
    return jnp.exp(-jnp.expm1(-c * jnp.log(jnp.maximum(L, 1e-9))) * g)


def spot_table(c):
    """(z, g) to read a gamma draw of shape 1/c off a standard normal, and (z, g) at the middles of SPOT_N equal parts."""
    a = 1 / c
    g = np.linspace(0.0, a + 12 * a ** 0.5 + 30.0, 20001)
    cdf = np.cumsum(np.concatenate([[0.0], np.diff(g) * np.exp((a - 1) * np.log((g[1:] + g[:-1]) / 2) - (g[1:] + g[:-1]) / 2 - math.lgamma(a))]))
    cdf = cdf / cdf[-1]
    nd = NormalDist()
    z = np.linspace(-5.0, 5.0, 1001)
    gz = np.interp([nd.cdf(v) for v in z], cdf, g)
    mid = (np.arange(SPOT_N) + 0.5) / SPOT_N
    return z, gz, np.array([nd.inv_cdf(v) for v in mid]), np.interp(mid, cdf, g)


# ---- drivers -------------------------------------------------------------------------------------

# drought as a line: growth 1 - b x shortage, shortage = 1 - the drought index, b a share of growth for each 1 of shortage, fitted
# on rings at a 170 mm store; (kind end, hard end); each set belongs to the evaporation its index was worked on, never crossed
DROUGHT_LINE_SETS = {
    "thornthwaite": ({"oak": (0.41, 1.28), "beech": (0.82, 2.35), "pine": (0.66, 1.50)}, (0.41, 2.35)),  # wold 2cbd255 drought_line_ends.yaml
    "runs": ({"oak": (0.36, 1.01), "beech": (0.72, 1.87), "pine": (0.59, 1.21)}, (0.36, 1.87)),  # wold 3b83258 drought_line_ends_runs.yaml: wold's own pet
    "sun": ({"oak": (0.33, 1.23), "beech": (1.04, 2.68), "pine": (0.79, 1.48)}, (0.33, 2.68)),  # experiments/drought_line_sun.yaml: FAO-56 Penman-Monteith, carried, no fresh proof
}
YOUNG_DRY_S = (0.08, 0.27)  # shortage of an ordinary year (Bavaria 2006-17) and of a dry one (2018-20), the reviewer's sums at 170 mm; the young's dry-year death runs between; assumed


def drought_line_b(names, end, slopes, over=()):
    """(T,) slopes of the set (DROUGHT_LINE_SETS) for the end (kind | hard); over: ((taxon, b), ...) in their place."""
    i = {"kind": 0, "hard": 1}[end]
    counted, lent = DROUGHT_LINE_SETS[slopes]
    o = dict(over)
    return np.array([o.get(t, counted.get(t, lent)[i]) for t in names], float)



@register(
    "drivers",
    "degree_day_drought",
    traits=("gdd5min_est", "alpha_min", "tcmin_est", "tcmin_surv", "twmin_est", "tw_seed", "wl_tol", "tcmax_est"),
    fields=("t_cold", "t_warm", "gdd5", "moisture", "site_fraction"),
    src="ForClim (bugmann1996forclim): degree-day and drought response; LPJ-GUESS bioclimatic limits",
)
def degree_day_drought(env, p, off=frozenset()):
    """env: t_cold, t_warm, gdd5, moisture, wetness, broadcast to (..., T). Returns factors."""
    one = jnp.ones_like(env["gdd5"] * p["gdd_min"])
    f_gdd = one if "gdd" in off else jnp.clip(1 - jnp.exp((p["gdd_min"] - env["gdd5"]) * GDD_K), 0, 1)
    dr = (1 - env["moisture"]) / (1 - p["alpha_min"])
    graded = env.get("drought_graded", False)
    hill = lambda d: 1 / (1 + (jnp.maximum(d, 0) / DROUGHT_HALF) ** DROUGHT_N)  # noqa: E731
    grow_graded = graded and not env.get("drought_growth_gate", False)
    f_drought = one if "drought" in off else (hill(dr) if grow_graded else jnp.sqrt(jnp.clip(1 - dr, 0, 1)))
    line = env.get("drought_line", False) and "drought" not in off
    if line:  # squared, as the square-root combine takes its root; kinds keeping their own limit as they were
        lin = jnp.clip(1 - p["dl_b"] * jnp.clip(1 - env["moisture"], 0, 1), 0, 1)
        f_drought = jnp.where(p["dl_keep"] > 0, f_drought, lin ** 2)
    f_wet = one if "wet" in off else jnp.clip(1 - env["wetness"] * (1 - p["wl_tol"]), 0, 1)
    if "cold" in off:
        est_cold, cold_hz = one, 0 * one
    else:
        est_cold = (env["t_cold"] >= p["tcmin_est"]) * (env["t_warm"] >= p["twmin_est"])
        cold_hz = COLD_HAZARD * (env["t_cold"] < p["tcmin_surv"])
    if "t_cold_year" in env:
        est_cold = est_cold * (env["t_cold_year"] <= p["tcmax_est"])
    m_est = env.get("moisture_est", env["moisture"])
    est_dry = hill((1 - m_est) / (1 - p["alpha_min"])) if graded and not env.get("drought_est_gate", False) else (m_est >= p["alpha_min"])
    if line and env.get("drought_line_entry", False):  # entry by the line itself, no door
        est_dry = jnp.where(p["dl_keep"] > 0, est_dry, lin)
    est_ok = est_cold * (env["gdd5"] >= p["gdd_min"]) * est_dry
    if "tx_flower" in env:  # taxa with a warmth limit on seed set crop this fraction of a full crop
        fert = jnp.interp(env["tx_flower"], jnp.asarray(LIME_TX, float), jnp.asarray(LIME_P, float))
        seed_ok = jnp.where(p["tw_seed"] > 0, fert, 1.0)
    else:
        seed_ok = env.get("t_warm_seed", env["t_warm"]) >= p["tw_seed"]
    if "bc_f" in p:  # beech's seed by summer warmth: today's number at and above BEECH_COLD_W0, never more
        seed_ok = seed_ok * p["bc_f"] ** (jnp.clip(BEECH_COLD_W0 - env["gdd5"], 0, None) / BEECH_COLD_STEP)
    s0, s1 = YOUNG_DRY_S
    extra = {"young_dry": p["dl_young"] * jnp.clip((1 - env["moisture"] - s0) / (s1 - s0), 0, None)} if line else {}
    return extra | {
        "f_gdd": f_gdd,
        "f_drought": f_drought,
        "f_wet": f_wet,
        "est_ok": est_ok * one,
        "cold_hazard": cold_hz,
        "seed_ok": seed_ok * one,
    }


@register(
    "drivers",
    "degree_day_soil_water",
    traits=("gdd5min_est", "alpha_min", "tcmin_est", "tcmin_surv", "twmin_est", "tw_seed", "wl_tol",
            "root_depth", "ellenberg_r"),
    fields=("t_cold", "t_warm", "gdd5", "tas", "swc_top", "swc_sub", "soil_depth", "flood_days",
            "base_status", "site_fraction"),
    src="prior: weald two-layer monthly bucket (two layers as in LPJ-GUESS; ForClim's is one layer, "
        "bugmann1996forclim); drought index = growing-season mean of min(1, supply/PET), supply reaching "
        "the subsoil by root_depth; growth response in ForClim's square-root form (Bassett 1964); "
        "alpha_min as an establishment gate as in LPJ-GUESS, on a different index; flood and base status "
        "per site class",
)
def degree_day_soil_water(env, p, off=frozenset()):
    """As degree_day_drought, with env["moisture"] the per-taxon soil-water index (..., C, T),
    plus flood stress and a base-status filter on establishment."""
    out = degree_day_drought(env, p, off)
    one = jnp.ones_like(out["f_gdd"])
    stress = jnp.clip(env["flood_days"] / FLOOD_FULL, 0, 1) * (1 - p["wl_tol"])
    if "flood" in off:
        stress = 0 * stress
    r_site = 2.0 + 6.0 * env["base_status"]
    f_base = 1 - BASE_WEIGHT * (1 - jnp.exp(-0.5 * ((r_site - p["ellenberg_r"]) / BASE_SD) ** 2))
    return out | {
        "flood_hazard": FLOOD_HAZARD * stress * one,
        "f_flood": (1 - stress) * one,
        "f_base": one if "base" in off else f_base * one,
    }


# ---- light ---------------------------------------------------------------------------------------


@register(
    "light",
    "layered_beer_lambert",
    traits=("cast",),
    state=("height",),
    src="ForClim light (bugmann1996forclim, Huber L0): flat 1 m layers, Beer-Lambert per taxon extinction",
)
def layered_beer_lambert(tau):
    """tau: (..., L) optical depth per layer. Returns (light at the middle of each layer, floor)."""
    above = jnp.cumsum(tau[..., ::-1], -1)[..., ::-1] - tau
    return jnp.exp(-(above + 0.5 * tau)), jnp.exp(-tau.sum(-1))


SIDE_B = 2.3  # metres light moves sideways per metre down, in the swap between stands: fitted to rays round single openings
SIDE_GROUND = 0.4  # the swap's weight between treeless ground and the rest: about 60 % of the stands touching a stand share its hectare
SIDE_CROWN = 0.5  # share of a tree's height its leaf is spread over, inside the swap only


def _leaf_spread():
    """(L, L): where the leaf held in each layer lies when spread over the top SIDE_CROWN of a tree with its top at mid layer."""
    z, out = np.arange(N_LAYERS) * LAYER_M, []
    for h in z + 0.5 * LAYER_M:
        on = np.clip(np.minimum(z + LAYER_M, h) - np.maximum(z, h * (1 - SIDE_CROWN)), 0, None)
        out.append(on / on.sum())
    return np.stack(out)


LEAF_SPREAD = _leaf_spread()


def swap_light(tau, share, bare, width, near, b=SIDE_B, ground=SIDE_GROUND):
    """Light in stands that swap it sideways with their neighbours, layer by layer from the top. tau: (..., C, L) of spread leaf;
    share: (..., C) of its cell each stand speaks for; bare: (C,) 1 on treeless ground; width: of a stand, m; near: sums a
    (..., C) field over each cell's eight neighbours and over C, giving (..., 1). Every pair moves as much one way as the other,
    so light is kept. Returns (light at the middle of each layer, floor, caught), a m2."""
    x = -jnp.expm1(-b * LAYER_M / width) / 8
    kinds = [(1 - bare) * 1.0, bare * 1.0]
    # weight with which a stand meets each kind of ground
    meet = [kinds[0] + ground * kinds[1], ground * kinds[0] + kinds[1]]
    row = sum(m * near(share * k) for m, k in zip(meet, kinds))

    def down(light, t):
        got = sum(m * near(share * k * light) for m, k in zip(meet, kinds))
        light = light + x * (got - row * light)
        return light * jnp.exp(-t), (light * jnp.exp(-0.5 * t), light * -jnp.expm1(-t))

    floor, (mid, caught) = jax.lax.scan(down, jnp.ones_like(tau[..., 0]), jnp.moveaxis(tau, -1, 0)[::-1])
    return jnp.moveaxis(mid[::-1], 0, -1), floor, caught.sum(0)


def layer_of(h):
    return jnp.clip(jnp.floor(h / LAYER_M).astype(jnp.int32), 0, N_LAYERS - 1)


# ---- growth --------------------------------------------------------------------------------------


EXPONENT = {"cube_root": 1 / 3, "square_root": 1 / 2, "multiplicative": 1.0}
COMBINE_SRC = {
    "square_root": "Huber 2018 R1: (prod GF)^(1/2), light inside; no theoretical or empirical basis",
    "cube_root": "ForClim (Bugmann 1996 eq. 2), Huber R0: (prod GF)^(1/3), light inside",
    "multiplicative": "JABOWA (Botkin et al. 1972): prod GF",
    "minimum": "Liebig's law of the minimum (Kienast 1987)",
    "geometric_light_outside": "weald v0.1: light x (prod of other GF)^(1/n); kept for comparison",
}


def combine(fs, how: str):
    if how == "minimum":
        out = fs[0]
        for f in fs[1:]:
            out = jnp.minimum(out, f)
        return out
    out = fs[0]
    for f in fs[1:]:
        out = out * f
    if how in EXPONENT:
        return out if how == "multiplicative" else out ** EXPONENT[how]
    raise ValueError(f"unknown combine rule {how!r}")


@register(
    "growth",
    "optimum_times_reduction",
    traits=("h_max", "canopy_yr", "lc"),
    state=("height",),
    src="ForClim / Huber R0-R1: optimum growth times a reduction factor of light, degree days, drought and "
    "waterlogging; logistic height curve bound to canopy_yr",
    options={"combine": tuple(COMBINE_SRC)},
)
def optimum_times_reduction(h, L, drv, p, how="square_root", light="weald", wet="inside"):
    """Returns (dh/dt, growth reduction factor R). light: weald (light_response at lc) | forclim1994 (eq. 3.24 by
    kla94, which can exceed 1 in full light for light-demanders, as printed). wet: inside the combine rule, or
    outside it, multiplying R in full (roots under water lost as light is)."""
    if light == "saturating":  # the shape below full light measured; full light as ForClim's, so open growth holds
        k = p["k_light"]
        f_light = light_response_94(jnp.ones_like(L), p["kla94"]) * L * (1 + k) / (L + k)
    else:
        f_light = light_response(L, p["lc"]) if light == "weald" else light_response_94(L, p["kla94"])
    other = [drv["f_gdd"], drv["f_drought"]] + ([drv["f_wet"]] if wet == "inside" else []) + ([drv["f_n"]] if "f_n" in drv else [])
    if how == "geometric_light_outside":
        R = f_light * combine(other, "multiplicative") ** (1.0 / len(other))
    else:
        R = combine([f_light] + other, how)
    R = R if wet == "inside" else R * drv["f_wet"]
    R = R * drv["f_poor"] if "f_poor" in drv else R
    R = R * drv["f_esc"] if "f_esc" in drv else R
    R = R * drv["f_food"] if "f_food" in drv else R
    g = p["r"] * h * jnp.clip(1 - h / p["h_max"], 0, 1) * R
    return g, R


# ---- mortality -----------------------------------------------------------------------------------


@register("mortality", "background_max_age", traits=("max_age",), src="ForClim, TreeMig: ln(100)/max_age")
def background_max_age(R, drv, p):
    return p["mort_bg"] + 0 * R


@register("mortality", "slow_growth_stress", src="ForClim: 0.368 yearly probability when growth is suppressed")
def slow_growth_stress(R, drv, p):
    return drv.get("stress_hazard", STRESS_HAZARD) * jnp.clip(1 - R / STRESS_R, 0, 1)


def slow_growth(h, g, R, p, capped="exempt"):
    """This year's growth counts as slow: diameter increment below SLOW_DD or R below STRESS_R.
    Past X_MAX of h_max weald's dbh no longer grows; with capped="exempt" those trees are judged
    on R alone."""
    dd = dbh(h + g, p["h_max"]) - dbh(h, p["h_max"])
    x = (h - H0) / (p["h_max"] - H0)
    abs_slow = dd < SLOW_DD
    if capped == "exempt":
        abs_slow = abs_slow & (x < X_MAX)
    return abs_slow | (R < STRESS_R)


@register("mortality", "slow_growth_forclim", state=("slow_years",))
def slow_growth_forclim(R, drv, p):
    return drv.get("stress_hazard", STRESS_HAZARD) * (drv["slow_years"] >= SLOW_YEARS) * drv.get("slow_on", 1.0)


# Deaths a year in 100 by diameter growth (cm/yr: under 0.03, 0.03-0.1, 0.1-0.2, 0.2-0.3, 0.3-0.5, over 0.5), trees from 10 cm,
# all causes, 25 building reserves of hulsmann2018 counted by the librarian (adult-death-by-growth-1.md). Missing cells take
# the neighbouring step's value.
GROWTH_DEATH_SCALE = 1.0  # the table's hazards times this, all kinds: as counted; the fit's best, 0.5, would make death stand in for entry's stem cap (closed-stand-today), range 0.5-2
GROWTH_DEATH_SIZE = 0.0  # and times (dbh / GROWTH_DEATH_REF)^-this: oak's rows by size give about 1; fitted (closed-stand-today), range 0-1.2
GROWTH_DEATH_REF = 20.0  # cm, about the table's middle size
GROWTH_DEATH_D = 10.0  # cm: the table's smallest trees; below it slow_growth_forclim keeps its own rate
GROWTH_DEATH_DD = (0.015, 0.065, 0.15, 0.25, 0.4, 0.6)  # the steps' middles; the outer two placed
GROWTH_DEATH = {"birch": (16, 10, 4.8, 2.7, 1.7, 1.1), "oak": (7.7, 9.3, 2.4, 0.8, 0.4, 0.2), "pine": (6.3, 3.2, 1.2, 0.3, 0.5, 0.3),
                "ash": (4.6, 4.6, 1.4, 0.6, 0.4, 0.3), "sycamore": (4.3, 1.0, 0.2, 0.1, 0.4, 0.4), "lime": (3.6, 0.6, 0.2, 0, 0, 0),
                "beech": (3.3, 1.2, 0.4, 0.3, 0.2, 0.4), "hornbeam": (1.6, 1.7, 0.3, 0.2, 0.1, 0.1)}
GROWTH_DEATH_AS = {"elm": "ash", "alder": "birch", "willow": "birch", "aspen": "birch", "hazel": "hornbeam",  # the librarian's guesses
                   "juniper": "pine", "yew": "hornbeam", "holly": "hornbeam", "spruce": "pine"}  # weald's guesses

# The same counts by thickness too (mortality "growth_size"): steps from 7, 15 and 30 cm, oak being sessile and common oak, not downy.
# None: no count, or one from under three reserves; GROWTH_DEATH_THIN says what stands in. Few deaths among many trees is a count, not a gap.
GROWTH_DEATH_SIZES = (7.0, 15.0, 30.0)  # cm, where each row starts
GROWTH_DEATH_BY_SIZE = {
    "birch": ((14.72, 6.65, None, None, None, None), (None, None, 4.51, 2.71, 1.57, None), (None, None, None, None, None, None)),
    "oak": ((19.31, 13.99, 6.73, None, None, None), (14.32, 7.93, 2.31, 0.66, 0.32, 0.12), (1.67, 2.66, 1.5, 0.9, 0.41, 0.15)),
    "pine": ((5.68, 4.59, 1.95, 1.18, 0.69, 0.25), (6.94, 2.66, 1.35, 0.38, 0.63, 1.15), (None, None, 0.38, 0, 0.19, 0)),
    "ash": ((None, 5.35, 1.55, 0.8, None, None), (None, 4.23, 1.29, 0.43, 0.54, None), (None, None, None, 0.8, 0.18, 0.27)),
    "sycamore": ((6.93, 3.23, None, None, None, None), (4.02, 0.74, 0.31, 0.26, None, None), (None, None, 0, 0, 0.25, None)),
    "lime": ((5.21, None, None, None, None, None), (None, None, None, None, None, None), (None, None, None, None, None, None)),
    "beech": ((4.42, 1.73, 0.73, 0.35, 0.53, None), (3.2, 1.06, 0.43, 0.31, 0.19, 0.26), (0.71, 0.93, 0.34, 0.36, 0.26, 0.4)),
    "hornbeam": ((3.94, 2.57, 0.83, 0.52, None, None), (1.07, 1.08, 0.24, 0.14, 0.06, 0), (0.51, None, 0.2, 0.11, 0, None)),
}
GROWTH_DEATH_THIN = "pooled"  # a None takes: pooled, the kind's row in GROWTH_DEATH | next, the nearest size with a count (the smaller first), else pooled


# counted_seed (palimpsest four-seed-numbers; librarian seeds-to-young-tree-1.md and counted.csv): seeds fallen for one young
# tree of 1.3 m in open ground, and the counted crop a m2 of crown a year that goes with it. Kinds not found borrow, marked.
SEEDS_PER_TREE = {"oak": 200.0, "pine": 600.0, "birch": 900.0, "hazel": 1000.0}
ASH_BY_LIGHT = 144.0  # ash fruits for one tree of 1.3 m, 64 to 304: 45 (20 to 95) a waiting seedling, 5 of 16 of which rise in a gap; deaths while waiting left out. Counted only with est_light "score" (bar 0.137, a guess from its tolerance score)
SEEDS_PER_TREE_AS = {"beech": "oak", "alder": "birch", "willow": "birch", "aspen": "birch",  # guesses
                     "juniper": "hazel", "yew": "hazel", "holly": "hazel"}
SEEDS_PER_TREE_RANGE = {"elm": (50.0, 1100.0), "lime": (50.0, 1100.0)}  # prior, a guess, no count: both ends run every time
CROP_COUNTED = {"oak": 13.0, "hazel": 7.0, "pine": 77.0, "birch": 36000.0, "lime": 300.0}
CROP_AS_IS = ("ash",)  # counted near TreeMig's own
CROP_CUT = 0.5  # TreeMig's crop is a most; its half for good and bad years where no crop is counted (TreeMigDocu 2023)


def seeds_per_tree(names, given=(), end=None, by_light=False):
    g = {t: v[("low", "high").index(end)] for t, v in SEEDS_PER_TREE_RANGE.items()} if end else {}
    g |= {"ash": ASH_BY_LIGHT} if by_light else {}
    g |= dict(given)
    out = np.array([g.get(t, SEEDS_PER_TREE.get(t, SEEDS_PER_TREE.get(SEEDS_PER_TREE_AS.get(t, ""), np.nan))) for t in names], float)
    if np.isnan(out).any():
        raise ValueError(f"no seeds per tree for {[t for t, v in zip(names, out) if np.isnan(v)]}: give Config.seeds_per_tree")
    return out


def counted_crop(names, seed_m2):
    return np.array([CROP_COUNTED.get(t, s if t in CROP_AS_IS else s * CROP_CUT) for t, s in zip(names, np.asarray(seed_m2, float))])


# slow young stems (slow-young-stems-1.md): yearly death of stems under SAPLING_D by the five-year mean ring width, mm (5 x diameter cm/yr)
YOUNG_SLOW_YEARS = 5  # dekker2009: growth the last five rings, deaths five years' worth
YOUNG_SLOW_BIRCH = ((0.33, 0.19), (0.5, 0.14), (1.0, 0.065), (2.0, 0.017))  # dekker2009 fig. 3, silver birch; held at both ends
YOUNG_SLOW_PINE = 0.091  # dekker2009 p. 461: Scots pine, 38 % in five years, no link with growth
YOUNG_SLOW_LOW = 0.044  # adult-death-by-growth-1.md: reserve stems 4-15 cm thickening under 0.3 mm a year; the kind end's level for kinds without a count
YOUNG_SLOW_PINE_TO = (2.0, 3.0)  # mm: pine's 0.091 holds to the first, then runs straight to birch's last at the second; assumed


def young_slow_p(dd, who, end):
    """Yearly death of a stem under SAPLING_D by its mean diameter growth dd (cm/yr); who 1 birch, 2 pine, 0 a kind without a
    count: at the hard end birch's curve, at the kind end birch's shape at YOUNG_SLOW_LOW; each held at its own ends."""
    ring = 5.0 * dd
    x, y = (jnp.asarray(v, float) for v in zip(*YOUNG_SLOW_BIRCH))
    birch = jnp.interp(ring, x, y)
    other = birch if end == "hard" else birch * (YOUNG_SLOW_LOW / YOUNG_SLOW_BIRCH[0][1])
    pine = jnp.interp(ring, jnp.asarray(YOUNG_SLOW_PINE_TO), jnp.asarray([YOUNG_SLOW_PINE, YOUNG_SLOW_BIRCH[-1][1]]))
    return jnp.where(who == 1, birch, jnp.where(who == 2, pine, other))


@register("mortality", "drought_young", src="young-drought-deaths-1.md: planted young only; one number for all kinds at two ends, a guess")
def drought_young(R, drv, p):
    """Stems under SAPLING_D: nought in an ordinary year, the end's yearly death in a dry one (YOUNG_DRY_S), straight between, capped."""
    return -jnp.log1p(-jnp.minimum(drv.get("young_dry", 0.0 * R), p["dl_young"])) * (drv["dbh"] < SAPLING_D)


@register("mortality", "slow_young", src="dekker2009 via slow-young-stems-1.md: stems under SAPLING_D by the five-year mean of growth")
def slow_young(R, drv, p):
    return drv.get("young_slow_hz", 0.0 * R) * (drv["dbh"] < SAPLING_D) * drv.get("young_slow_on", 1.0)


def shared_room(offer, light, est_ok, room, fit="inside"):
    """Entry a year (..., T) from one shared room: offers (young a m2 the seed would make) meet each other's only so far as the
    other has the kind's light; inside: est_ok cuts the offers, so the room refills; outside: est_ok stands beside light,
    cutting what a kind wins in full. Returns (rate, the offers each kind meets, the offers used)."""
    if fit == "outside":
        light = light * est_ok
    else:
        offer = offer * est_ok
    li, lj = light[..., :, None], light[..., None, :]
    seen = jnp.where(li > 0, jnp.minimum(1.0, lj / jnp.where(li > 0, li, 1.0)), 0.0)
    E = jnp.einsum("...ij,...j->...i", seen, offer)
    rate = jnp.where((E > 0) & (light > 0), room * -jnp.expm1(-E / room) * offer / jnp.where(E > 0, E, 1.0) * light, 0.0)
    return rate, E, offer


def growth_death_rows(names):
    """(T, 6) yearly death probabilities by growth step, per taxon."""
    return np.array([GROWTH_DEATH[t if t in GROWTH_DEATH else GROWTH_DEATH_AS[t]] for t in names], float) / 100


def growth_death_size_rows(names):
    """(T, 3, 6) yearly death probabilities by thickness and growth step, per taxon, the thin cells filled by GROWTH_DEATH_THIN."""
    if GROWTH_DEATH_THIN not in ("pooled", "next"):
        raise ValueError(f"GROWTH_DEATH_THIN: pooled | next, not {GROWTH_DEATH_THIN!r}")
    out = []
    for t in names:
        kind = t if t in GROWTH_DEATH else GROWTH_DEATH_AS[t]
        rows, pooled = GROWTH_DEATH_BY_SIZE[kind], GROWTH_DEATH[kind]
        near = ((0, 1, 2), (1, 0, 2), (2, 1, 0)) if GROWTH_DEATH_THIN == "next" else ((0,), (1,), (2,))
        out.append([[next((rows[j][i] for j in near[z] if rows[j][i] is not None), pooled[i]) for i in range(len(pooled))] for z in range(len(rows))])
    return np.array(out, float) / 100


def _by_growth(drv, y):
    """The yearly death probability at each stem's growth, straight between the steps' middles."""
    dd, x = drv.get("dd_table", drv["dd"]), GROWTH_DEATH_DD
    pr = y[0] + 0 * dd
    for i in range(len(x) - 1):
        w = jnp.clip((dd - x[i]) / (x[i + 1] - x[i]), 0.0, 1.0)
        pr = jnp.where(dd >= x[i], y[i] + w * (y[i + 1] - y[i]), pr)
    return pr


@register("mortality", "growth_table", src="hulsmann2018 via librarian adult-death-by-growth-1.md")
def growth_table(R, drv, p):
    """Hazard of death from slow diameter growth, read straight between the steps' middles, less the model's own age death
    (mort_bg) and floored at nought, so that with it the sum is the table's wherever the table is larger."""
    pr = _by_growth(drv, [p[f"gd{i}"] for i in range(len(GROWTH_DEATH_DD))])
    size = (jnp.maximum(drv["dbh"], GROWTH_DEATH_D) / GROWTH_DEATH_REF) ** -p.get("gd_size", GROWTH_DEATH_SIZE)
    table = -jnp.log1p(-pr) * p.get("gd_scale", GROWTH_DEATH_SCALE) * size
    return jnp.maximum(table - p["mort_bg"], 0.0) * (drv["dbh"] >= GROWTH_DEATH_D)


@register("mortality", "growth_size", src="hulsmann2018 via librarian adult-death-by-growth.csv")
def growth_size(R, drv, p):
    """growth_table with a row for each step of thickness, from 7 cm, as counted: no scale and no curve by size."""
    d = drv["dbh"]
    at = sum((d >= z).astype(int) for z in GROWTH_DEATH_SIZES[1:])
    pr = _by_growth(drv, [jnp.where(at == 0, p[f"gs0_{i}"], jnp.where(at == 1, p[f"gs1_{i}"], p[f"gs2_{i}"])) for i in range(len(GROWTH_DEATH_DD))])
    return jnp.maximum(-jnp.log1p(-pr) - p["mort_bg"], 0.0) * (d >= GROWTH_DEATH_SIZES[0])


def wet_limit_sat(wl_tol):
    """Days of growing-season saturation a taxon stands: its waterlogging score (1 + 4 wl_tol) through
    WL_SCORE_DAYS, interpolated in log days."""
    sc, dd = (jnp.asarray([a for a, _ in WL_SCORE_DAYS], float), jnp.log(jnp.asarray([b for _, b in WL_SCORE_DAYS])))
    return jnp.exp(jnp.interp(1 + 4 * wl_tol, sc, dd))


def wet_room(water_depth, p, winter=WET_WINTER):
    """Growth factor (..., T) on wet ground: the share of roots under water each month, beta^(100 depth), growing
    season in full and other months at weight winter, summed over six months and capped at 1, slows growth by
    1 - wl_tol of it. water_depth (..., 12) m below the surface."""
    a, b = WET_SEASON
    under = p["root_beta"] ** (100.0 * jnp.maximum(water_depth, 0.0))[..., None, :].swapaxes(-1, -2)  # (..., 12, T)
    w = jnp.where((jnp.arange(12) >= a) & (jnp.arange(12) < b), 1.0, winter)[:, None]
    s = jnp.minimum((under * w).sum(-2) / (b - a), 1.0)
    return 1 - s * (1 - p["wl_tol"])


def wet_stress(water_depth, flood_days, depth, p, ramp="season", days="score", flood_entry=False):
    """water_depth (..., 12) m below the surface, flood_days (...). Returns (over, beyond), each (..., T): over > 1
    where saturated days or flood days pass the taxon's limit; beyond in [0, 1], how far toward full drowning.
    ramp season: beyond reaches 1 when wet the whole season (or flooded all year), from the limit, for every taxon;
    double: at twice the limit; months: WET_RAMP_DAYS past the limit, the same slope for every taxon.
    days score: the saturation limit from wl_tol alone; direct: sat_lim where it was seen over repeated seasons
    (sat_lim_repeated), a one-season test being only a lower bound; direct_any: any sat_lim; score_or_flood: at
    least the selected flood_lim (including fnr_checked); direct_or_flood: repeated-season sat_lim (keeping alder's
    183 d on permanently saturated peat) and at least the selected flood_lim.
    flood_entry uses seedling trials for over only. trial_entry does the same for saturation. Adult ramps keep the original limits."""
    a, b = WET_SEASON
    if days not in ("direct", "direct_any", "direct_or_flood", "trial_entry", "score", "score_or_flood"):
        raise ValueError(f"unknown wet_days: {days!r}")
    if ramp not in ("months", "season", "double"):
        raise ValueError(f"unknown wet_ramp: {ramp!r}")
    sat = (WET_DAYS * (water_depth[..., a:b] <= depth)).sum(-1)[..., None]
    fd = flood_days[..., None]
    ls, lf = wet_limit_sat(p["wl_tol"]), p["flood_lim"]
    if days in ("direct", "direct_or_flood", "trial_entry"):  # a taxon's own evidence over repeated seasons outranks the score table
        ls = jnp.where(jnp.isnan(p["sat_lim"]) | ~(p["sat_lim_repeated"] == 1), ls, p["sat_lim"])
    if days == "direct_any":
        ls = jnp.where(jnp.isnan(p["sat_lim"]), ls, p["sat_lim"])
    if days in ("score_or_flood", "direct_or_flood"):  # saturation is milder than standing water: at least the flood-day limit
        ls = jnp.maximum(ls, lf)
    entry = lf
    if flood_entry:
        trial = p["flood_entry_min"]
        entry = jnp.where(jnp.isnan(trial), lf, jnp.maximum(lf, trial))
    sat_entry = ls
    if days == "trial_entry":
        # Standing water also saturates the soil. Keep adult ls on repeated evidence.
        trial = p["flood_entry_min"]
        sat_entry = jnp.where(jnp.isnan(trial), ls, jnp.maximum(ls, trial))
    over = jnp.maximum(sat / sat_entry, fd / entry)
    if ramp == "months":
        return over, jnp.clip(jnp.maximum(sat - ls, fd - lf) / WET_RAMP_DAYS, 0, 1)
    if ramp == "double":
        return over, jnp.clip(jnp.maximum(sat / ls, fd / lf) - 1, 0, 1)
    season = WET_DAYS * (b - a)
    beyond = jnp.maximum((sat - ls) / jnp.maximum(season - ls, 1.0), (fd - lf) / jnp.maximum(365.0 - lf, 1.0))
    return over, jnp.clip(beyond, 0, 1)
# wet_slope (trees-by-water-depth-1.md): growth by the season's mean water depth, m, months cut at WET_CAP; best from WET_CAP
WET_CAP = 0.5  # m: no month gains past this; standing water counts as 0
WET_SLOPE_D = (0.0, 0.1, 0.3, 0.5)  # m, the depths of the points below
WET_SLOPE_GROWTH = {  # share of best growth at WET_SLOPE_D; huikari1967 middle rows, the librarian's sums
    ("pine", "poor"): (0.2, 0.8, 0.9, 1.0),  # unfed peat; 0 m has no unfed plot: the fed plot's 0.2
    ("pine", "fed"): (0.2, 0.6, 0.9, 1.0),
    ("birch", "hard"): (0.2, 0.65, 0.8, 1.0),  # 0 m a gap: hard as pine
    ("birch", "kind"): (0.65, 0.65, 0.8, 1.0),
}
WET_SLOPE_ENTRY = {  # (depth m, share of young alive after three summers, taken at entry), straight between, all past the last
    "kind": ((0.1, 0.65), (0.2, 1.0)),  # saarinen2013 sown: 9/22 over 15/24 within 10 cm, highest July-August water
    "hard": ((0.07, 0.58), (0.35, 1.0)),  # pearson2011 planted: 33 over 57 % at 7 cm, May-October mean
    "birch_hard": ((0.0, 0.03), (0.07, 0.58), (0.35, 1.0)),  # mcvean1956: 4 of 125 just-sprouted on waterlogged soil
}
# Nordin et al. 2023 fig. 6, fitted in experiments/planted_entry.py. Full survival relative to dry at Pearson's 35 cm
# is a prior. Pine hits the lower bound at the surface. These are planted stock, not newly germinated seeds.
# Misses the hinge beside the depression. Sensitivity only.
PLANTED_ENTRY = {
    "pine": ((0.0, 0.0), (0.35, 1.0)),
    "birch": ((0.0, 0.30), (0.35, 1.0)),
}
# Height growth of seedlings by water depth (Config.seedling_wet), a share of the best, (depth m, share), May-October mean of
# months cut to 0..WET_CAP. Pine: Pearson 2011 section 3.2.3, leaders of 5.5, 12.3 and 13.5 cm at 7, 35 and 43 cm, planted, on
# peat. At 0 m a GUESS, WET_SLOPE_GROWTH's 0.2. Birch: hard as pine (a GUESS); kind is Lanta & Hazukova 2005, planted downy birch
# that put on no less weight at 11.7 cm than at 34.3 (2.44 g against 1.18, cut to the same), its 0 m WET_SLOPE_GROWTH's 0.65.
# birch_paired: the same trial's 11.7 cm, its 0 m FITTED (0.23 to 0.44) so that birch in wet hollows does 1.65 (1.5 to 1.8) times as
# well against dry ground as pine beside it, conditional on pine’s guessed 0.2 at the surface (Nordin et al. 2023, silver birch, fig. 7; experiments/planting_positions.yaml).
SEEDLING_WET = {
    "pine": ((0.0, 0.2), (0.07, 0.41), (0.35, 0.91), (0.43, 1.0)),
    # Kaunisto 75(2), table 16, unfertilised sown pine at constant water levels. Mean of 9.8/10 and 8.3/9.5.
    # Keep the surface prior and leave dry stress to drought. This is a greenhouse sensitivity only.
    "pine_steady": ((0.0, 0.2), (0.10, 0.93), (0.29, 1.0)),
    # Saarinen 2013 figs 7B and 8B, sown on scalped peat. Hold the surface prior to the fitted depth.
    "pine_sown": ((0.13, 0.2), (0.35, 1.0)),
    "birch_kind": ((0.0, 0.65), (0.117, 1.0)),
    "birch_paired": ((0.0, 0.34), (0.117, 1.0)),
}
WET_SURFACE_D = 0.04  # m: grown trees die of water only with the season's mean above this (Kivalo's birch at 4 cm lived)


def wet_capped(water_depth, months):
    """water_depth (..., 12) cut to 0..WET_CAP, the months given; (..., len(months))."""
    return jnp.clip(water_depth[..., list(months)], 0.0, WET_CAP)


def wet_slope_growth(d, points):
    """Share of best growth at the season's mean depth d (m, capped), from points at WET_SLOPE_D."""
    return jnp.interp(d, jnp.asarray(WET_SLOPE_D), jnp.asarray(points, float))


def wet_slope_entry(d, points):
    """Share of entering young alive after three summers at depth d (m, capped): straight between points, held at the ends."""
    x, y = zip(*points)
    return jnp.interp(d, jnp.asarray(x, float), jnp.asarray(y, float))


def seedling_wet(d, points):
    """Share of best height growth of seedlings at depth d (m, capped): straight between points, held at the ends."""
    x, y = zip(*points)
    return jnp.interp(d, jnp.asarray(x, float), jnp.asarray(y, float))


def wet_slope_hazard(d):
    """Yearly hazard of grown trees at the season's mean depth d: WET_HAZARD at the surface, nought from WET_SURFACE_D."""
    return WET_HAZARD * jnp.clip((WET_SURFACE_D - d) / WET_SURFACE_D, 0.0, 1.0)


def wet_growth(water_depth, depth, p):
    """Growth factor (..., T) from growing-season days saturated within depth: sat_growth at sat_lim days, straight
    from 1 at none; NaN where a taxon has no sourced figure."""
    a, b = WET_SEASON
    sat = (WET_DAYS * (water_depth[..., a:b] <= depth)).sum(-1)[..., None]
    return 1 - (1 - jnp.minimum(p["sat_growth"], 1.0)) * jnp.minimum(sat / p["sat_lim"], 1.0)


VERY_POOR_BASE = 0.12  # wold's bog, mapped or grown, is 0.1 (mapped since wold 3f55288; before it, or with bog_soil=False, mapped peat is mixed with rock, 0.125 and over), its most acid rock 0.15
# pyatt2001esc (FC Bulletin 124) Fig. 9 (AT5, day-degrees over 5 C) and Fig. 11 (DAMS, quine1993revised): each kind's (very
# suitable from, unsuitable below) in AT5 and (very suitable below, unsuitable from) in DAMS, edges read off the figures where a
# class ends inside a column. POK matches oak's degree-day traits. SS stays suitable to the cold edge plotted.
ESC_WARM = {
    "beech": (1200., 775.), "pine": (975., 575.), "birch": (975., 490.), "aspen": (975., 685.),
    "oak": (1475., 1090.), "ash": (1200., 775.), "elm": (1200., 975.), "alder": (1200., 875.),
    "lime": (1475., 1090.), "sycamore": (1200., 775.), "hornbeam": (1475., 1090.),
    "cherry": (1200., 875.), "spruce": (975., 375.),
}
ESC_WIND = {
    "beech": (14., 20.), "pine": (14., 18.), "birch": (14., 20.), "aspen": (14., 18.),
    "oak": (12., 18.), "ash": (14., 18.), "elm": (14., 18.), "alder": (12., 18.),
    "lime": (12., 16.), "sycamore": (14., 20.), "hornbeam": (14., 16.),
    "cherry": (12., 18.), "spruce": (14., 22.),
}
# Priors for both axes. Keep the existing upland loans, use alder for its relative hazel,
# cherry for its relative crab apple and shade-tolerant beech for the two woodland evergreens.
ESC_LOANS = {
    "rowan": "birch", "willow": "birch", "white_willow": "birch", "juniper": "birch",
    "hazel": "alder", "crab_apple": "cherry", "holly": "beech", "yew": "beech",
}
ESC_SHARE = (1.0, 0.625 / 0.875, 0.25 / 0.875)  # each class's middle yield ratio (very suitable 0.75-1, suitable 0.5-0.75, unsuitable under 0.5), as a share of very suitable's
ESC_HALF = (100.0, 1.0)  # half a column of each figure: the slope's run either side of a class edge, AT5 and DAMS


def esc_ramp(x, vs, u, rising, floor=True):
    """Share by one driver: very suitable's 1 past vs, unsuitable's middle past u, linear through the edges' means and the suitable middle.
    floor False: past unsuitable's middle the last slope runs on to 0 (the class reaches down to nothing)."""
    a, b, c = ESC_SHARE
    if rising:  # warmth: more is better; vs > u
        w = ESC_HALF[0]
        xs = jnp.stack([u - w, u, 0.5 * (u + vs), vs, vs + w], -1)
    else:  # wind: less is better; vs < u, mirrored
        w = ESC_HALF[1]
        xs = jnp.stack([-(u + w), -u, -0.5 * (u + vs), -vs, -(vs - w)], -1)
        x = -x
    ys = jnp.asarray([c, 0.5 * (b + c), b, 0.5 * (a + b), a])
    below = c if floor else jnp.clip(c - (xs[..., 0] - x) * (ys[1] - ys[0]) / jnp.maximum(xs[..., 1] - xs[..., 0], 1e-9), 0, c)
    out = jnp.where(x <= xs[..., 0], below, jnp.where(x >= xs[..., 4], a, 0.0))
    for i in range(4):
        x0, x1 = xs[..., i], xs[..., i + 1]
        t = jnp.clip((x - x0) / jnp.maximum(x1 - x0, 1e-9), 0, 1)
        inside = (x > x0) & (x <= x1)
        out = jnp.where(inside, ys[i] + t * (ys[i + 1] - ys[i]), out)
    return out


def esc_share(at5, dams, p, floor=True):
    """Growth share by ESC climate, worst of warmth and wind; at5, dams (..., 1, 1) -> (..., 1, T)."""
    w = esc_ramp(at5, p["esc_w_vs"], p["esc_w_u"], True, floor)
    d = esc_ramp(dams, p["esc_d_vs"], p["esc_d_u"], False, floor)
    return jnp.minimum(w, d)


# Stature by exposure: Worrell's General Yield Class of Sitka spruce in the northern uplands (worrell1987predicting, FC Bulletin 72,
# App. 2: GYC = 20.95 - 0.032 elevation - 1.02 tatter + 0.081 AT + 0.0332 topex + 1.17 sin(aspect) + 0.328 cos(aspect) - 1.73
# {hilltop} ...; its zones fold tatter and AT at sea level into the GYC at 350 m, topex 30, aspect nil), taken as a share of the
# zone's for every kind, and turned into a tallest height by each kind's top height at 60 years against yield class in Booklet 34
# (checks/data/bk34_main_crop.csv: pine SP, birch SAB, beech, oak; the rest as birch, a guess).
WORRELL = {"elevation": -0.032, "topex": 0.0332, "sin": 1.17, "cos": 0.328, "hilltop": -1.73, "elev0": 350.0, "topex0": 30.0}
HEIGHT_BY_YC = {"pine": 0.532, "birch": 0.359, "beech": 0.646, "oak": 0.545}
HEIGHT_BY_YC_AS = 0.359  # birch's, for kinds the tables leave out: a guess


def worrell_share(elevation, topex, aspect_deg, hilltop, zone):
    """Worrell's GYC at a cell over its zone's (350 m, topex 30, no aspect), not below 0. aspect_deg None on flat ground."""
    w = WORRELL
    asp = 0.0 if aspect_deg is None else w["sin"] * np.sin(np.radians(aspect_deg)) + w["cos"] * np.cos(np.radians(aspect_deg))
    g = zone + w["elevation"] * (elevation - w["elev0"]) + w["topex"] * (topex - w["topex0"]) + asp + w["hilltop"] * hilltop
    return np.maximum(g, 0.0) / zone


def stature_cap(h_max, share, b):
    """Tallest height at a cell: h_max x share^b, the share capped at 1 (no taller than the library's h_max)."""
    return h_max * jnp.clip(share, 0.0, 1.0) ** b


ESC_SUITABLE = 0.625  # pyatt2001esc p. 34: suitable is a yield ratio of 0.5-0.75; the middle


def very_poor(base_status, p, unsuitable, parts):
    """Very Poor ground (ESC's unflushed bog) by base status: growth by ESC's yield ratio (suitable 0.625,
    unsuitable the given 0-0.5, unrated 1) and entry by poor_peat_entry (unrated 1). base_status (..., 1) -> (..., T)."""
    poor = base_status <= VERY_POOR_BASE
    esc = p["very_poor_esc"]
    ratio = jnp.where(jnp.isnan(esc), 1.0, jnp.where(esc > 0.5, ESC_SUITABLE, unsuitable))
    entry = jnp.where(jnp.isnan(p["poor_peat_entry"]), 1.0, p["poor_peat_entry"])
    out = {}
    if parts in ("growth", "both"):
        out["f_poor"] = jnp.where(poor, ratio, 1.0)
    if parts in ("entry", "both"):
        out["est_poor"] = jnp.where(poor, entry, 1.0)
    return out


# Growth by soil food, very poor, poor, medium, rich, very rich, then carbonate: pyatt2001esc Fig. 14 p. 33, thirds of the range of
# yield class, its makers' judgement for timber. T top third, M middle, N under it. Kinds not in it are not braked.
SOIL_FOOD = {"pine": "MTTMMN", "oak": "NMTTTN", "beech": "NMTTTM", "ash": "NNMTTM", "elm": "NNMTTN", "birch": "MTTTMN", "alder": "NMTTTN",
             "hornbeam": "NMTTTN", "lime": "NNMTTM"}
# Where trees measured go against the guide on poor ground: planted side by side on sand of pH 4.3 lime made 34.0 m2/ha, beech 25.6 and
# pedunculate oak 19.9 (reich2005linking table 1), and beech and sessile oak grow nearly as tall on sour ground as on rich. Very poor
# ground stays the guide's for all three; for sessile oak that stands against its height there, 22 to 25 m of 28.
SOIL_FOOD_MEASURED = {"lime": "NTTTTM", "oak": "NTTTTN", "beech": "NTTTTM"}
SOIL_FOOD_CARBONATE = 5.0  # the ground's soil_food at or past this is carbonate ground, not a step beyond very rich
SOIL_FOOD_M = 0.71  # the middle third's middle over the top third's, 0.625 / 0.875


def soil_food_rows(names, under, measured=False, lent=()):
    """(T, 6) share of full growth by soil food; under: the share where the guide puts a kind below its middle third; measured:
    SOIL_FOOD_MEASURED's rows in place of the guide's; lent: ((kind, the kind whose row it takes), ...), a guess by name."""
    table = SOIL_FOOD | (SOIL_FOOD_MEASURED if measured else {})
    if odd := [k for k, _ in lent if k not in names] + [o for _, o in lent if o not in table]:
        raise ValueError(f"soil_food_lent: no such kind here, or no row to lend: {odd}")
    if own := [k for k, _ in lent if k in table]:
        raise ValueError(f"soil_food_lent: {own} have rows of their own, from a source")
    table = table | {k: table[o] for k, o in lent}
    v = {"T": 1.0, "M": SOIL_FOOD_M, "N": float(under)}
    return np.array([[v[c] for c in table.get(t, "TTTTTT")] for t in names], float)


def soil_food_missing(names, lent=()):
    """Kinds with no row, which no ground brakes: an advantage over the rest wherever the others are braked."""
    return [t for t in names if t not in SOIL_FOOD and t not in dict(lent)]


def f_soil_food(food, p):
    """Share of full growth (..., T) at soil food (...): 0 very poor to 4 very rich, straight between the guide's classes; from
    SOIL_FOOD_CARBONATE the carbonate class. It brakes growth, and through it kills: stems slowed past the slow-growth rules' bars die."""
    x, y = jnp.clip(food, 0.0, 4.0)[..., None], [p[f"sf{i}"] for i in range(6)]
    out = y[0] + 0 * x
    for i in range(4):
        out = jnp.where(x >= i, y[i] + (x - i) * (y[i + 1] - y[i]), out)
    return jnp.where(food[..., None] >= SOIL_FOOD_CARBONATE, y[5], out)


def f_nitrogen(n_avail, ntol):
    """bugmann1994ecology eq. 3.27: max(1 - exp(kN1 (AvN - kN2)), 0) for kNTol class 1-3; n_avail (...),
    ntol (T,) -> (..., T)."""
    i = jnp.clip(jnp.round(ntol).astype(int) - 1, 0, 2)
    k1, k2 = jnp.asarray(N_K1)[i], jnp.asarray(N_K2)[i]
    return jnp.maximum(1 - jnp.exp(k1 * (n_avail[..., None] - k2)), 0.0)


@register("mortality", "flood_stress", traits=("wl_tol",), fields=("flood_days",),
          src="prior: hazard rises with flood days, less for waterlogging-tolerant taxa")
def flood_stress(R, drv, p):
    return drv.get("flood_hazard", 0.0) + 0 * R


# Petritan 2007 p. 405 (via librarian light-by-tree-1.md section 3): saplings about 15 years old dead in 3 years at 5 % / 10 %
# light, beech 32 / 3 %, ash 40 / 8 %, sycamore 57 / 13 %, near none at 15 %. The paper's p. 406 gives the same trees over TEN
# years, 75 / 10, 85 / 20, 95 / 40, which these hazards return to within 5 points. One curve for every taxon, h = H5 exp(-(L -
# 0.05) / S): H5 the geometric mean of the three hazards at 5 %, S the mean of each tree's fall from 5 to 10 %.
SHADE_DEAD = {"beech": (0.32, 0.03), "ash": (0.40, 0.08), "sycamore": (0.57, 0.13)}
_h = {t: (-math.log1p(-a) / 3, -math.log1p(-b) / 3) for t, (a, b) in SHADE_DEAD.items()}
SHADE_H5 = math.exp(sum(math.log(a) for a, _ in _h.values()) / len(_h))
SHADE_L5 = 0.05
SHADE_S = sum(SHADE_L5 / math.log(a / b) for a, b in _h.values()) / len(_h)
SHADE_CURVES = {t: (a, SHADE_L5 / math.log(a / b)) for t, (a, b) in _h.items()}  # each tree's (hazard at 5 %, fall)
SHADE_SCORE = {"beech": 4.56, "ash": 2.66}  # niinemets2006tolerance; sycamore not in the table at hand

# Young trees dead a year by the light at their crown, each kind from its own source: hazard = floor + amp exp(-(L - SHADE_L5) / s).
# ash and beech "high": petritan2007 p. 405's fitted model, the same curves as SHADE_CURVES, which fade to nought in full light.
# beech "low": kunstler2005's count, 2 % a year at 5 % light and 1 to 2 % above, so a floor of 1.5 % with s a guess.
# oak: kunstler2005's counted downy oak, least squares on his five lights (16 % a year at 5 %, 13 at 10, 9 at 20, 6 at 50, 5 in
# the open), which the fit returns to within 0.4 points. Downy oak stands in for ours, and below 20 % light that is a loan.
# Oak's floor holds deaths weald counts already (drought, old age, slow growth over 4 cm): see the page, which shows both.
YOUNG_DEATH_MEASURED = {"ash": (0.0, *SHADE_CURVES["ash"]), "beech_high": (0.0, *SHADE_CURVES["beech"]),
                        "beech_low": (0.01511, 0.00509, 0.05), "oak": (0.05129, 0.12306, 0.1485)}


def young_death_measured(names, beech="high"):
    """(floor, amp, s, on) a taxon, on 0 where no count stands and the counted rule holds."""
    if beech not in ("low", "high"):
        raise ValueError("young_beech: low | high")
    have = {"ash": "ash", "beech": f"beech_{beech}", "oak": "oak"}
    return np.array([(*YOUNG_DEATH_MEASURED[have[t]], 1.0) if t in have else (0.0, 0.0, 1.0, 0.0) for t in names], float).T


def death_kin(names, scores):
    """For each taxon, (the tree whose death curve it takes, how chosen): its own; else nearest in lowest light; else
    nearest in shade score."""
    sc = dict(zip(names, scores))
    out = []
    for t in names:
        if t in SHADE_CURVES:
            out.append((t, "measured"))
        elif (a := _nearest(t, LOWEST_LIGHT, SHADE_CURVES)) is not None:
            out.append((a, "lowest light"))
        else:
            out.append((min(SHADE_SCORE, key=lambda a: abs(SHADE_SCORE[a] - sc[t])), "shade score"))
    return out


@register("mortality", "shade_light", src="petritan2007 via SHADE_DEAD: hazard by light at the crown")
def shade_light(R, drv, p):
    h5, sl = p.get("shade_h5", SHADE_H5), p.get("shade_s", SHADE_S)
    return h5 * jnp.exp(-(drv["light"] - SHADE_L5) / sl) + 0 * R


@register("mortality", "shade_young", src="young_light counted: young_shade_p by the light at the crown, faded by young_weight")
def shade_young(R, drv, p):
    return drv["shade_young_hz"] + 0 * R


@register("mortality", "cold_dieback", traits=("tcmin_surv",), src="landsim tcmin_surv")
def cold_dieback(R, drv, p):
    return drv["cold_hazard"] + 0 * R


# Diseases of today's Britain, off unless Config.disease names an end. Without disease_arrival both start everywhere,
# no waves. Yearly shares that die.
# Elm: greig1983 (Greig & Gibbs, FC Bulletin 60, pp. 14-15), marked trees counted 1977 to 1980: six 1 km2 plots in Scotland with
# no control, 1 to 3 % dead in all (0.7 % a year); one rural plot in north-west England, 2 to 65 % (29 % a year).
# Between them, all southern England, elms over 6 m: about 4 % dead or dying in 1971 and 70 % in 1978, 15 % a year.
DISEASES = ("elm_disease", "ash_dieback")
# Prior (#113), near radii in km per year in DISEASES order. Actual speed depends on living hosts.
DISEASE_REACH = {"slow": (3, 30), "middle": (6, 50), "fast": (10, 70)}
ELM_DISEASE = {"low": 0.007, "high": 0.29}
ELM_DISEASE_D = 10.0  # cm: below it elms are passed over
# Ash, by trunk under 5 cm, 5 to 25, over 25. High: marcais2017, France and Belgium, 6 to 9 years after the disease came. Low:
# klesse2021, the Swiss inventory of 2019 less the deaths before the disease (2.0 - 0.4 % under 26 cm, 0.9 - 0.3 % over), and
# under 5 cm the high end's step between its two smaller classes, a guess. Counted in Britain, all sizes together, over the first
# five years (coker2019 table 1): nine Kent woods 0.7 % a year, one other wood 4.3 %.
ASH_DIEBACK_D = (5.0, 25.0)
ASH_DIEBACK = {"low": (0.053, 0.016, 0.006), "high": (0.35, 0.105, 0.032)}
# Share of ash it never kills, fixed for a tree's life and not inherited. High: 5 to 10 % of trees are much less harmed than their
# neighbours (John Innes Centre). Low: coker2019's curve of deaths in 36 woodland counts levels off at 60 %.
ASH_TOLERANT = {"low": 0.40, "high": 0.05}


def disease_params(names, end, spared=None):
    """Per taxon: the yearly hazard of elm disease; of ash dieback by size, for trees it can kill; the share it spares. The counted
    rates are of all ash, so those that can die take 1 / (1 - spared) times as much. spared: in place of ASH_TOLERANT's."""
    elm = np.array([float(t == "elm") for t in names])
    ash = np.array([float(t == "ash") for t in names])
    spared = ASH_TOLERANT[end] if spared is None else spared
    out = {"dis_elm": -math.log1p(-ELM_DISEASE[end]) * elm, "dis_spared": spared * ash}
    out |= {f"dis_ash{i}": -math.log1p(-v / (1 - spared)) * ash for i, v in enumerate(ASH_DIEBACK[end])}
    return {k: jnp.asarray(v) for k, v in out.items()}


@register("mortality", "elm_disease", src="greig1983: marked elms in Britain, 1977 to 1980")
def elm_disease(R, drv, p):
    return p["dis_elm"] * (drv["dbh"] >= ELM_DISEASE_D) + 0 * R


@register("mortality", "ash_dieback", state=("tol",), representations=("individuals",), src="marcais2017, klesse2021, coker2019")
def ash_dieback(R, drv, p):
    d, (d1, d2) = drv["dbh"], ASH_DIEBACK_D
    by_size = jnp.where(d < d1, p["dis_ash0"], jnp.where(d <= d2, p["dis_ash1"], p["dis_ash2"]))
    return by_size * (drv["tol"] >= drv.get("spared_line", p["dis_spared"])) + 0 * R


# Ash's tolerance passed on by seed (Config.ash_inherit), the threshold model: a hidden score A + E of variance 1, A passed on with
# variance h2, E luck. A tree is spared if its score is over the line that spares the starting share where A is 0 on average. Its own
# draw stays the uniform one of ASH_TOLERANT, low being tolerant, and is E.
# Seed and seedlings are pools: by where they come from, their number, sum of A and sum of A squared, so merging keeps mean and spread.
ASH_POOLS = ("home", "outside pollen", "outside seed")


def spared_line(a, h2, spared):
    """Chance of being spared, given what a tree has from its parents: the line its own draw is held against."""
    return spared if h2 == 0 else ndtr((a + ndtri(spared)) / (1 - h2) ** 0.5)


def ash_seed_pools(home, mothers, fathers, outside, h2, pollen_out, seed_out):
    """(..., 3 pools, 3): share of the seed, and that share's part of the mean of A and of A squared. home, outside: ash seed landing from
    the wood's own trees and from beyond; mothers (..., 3) landing sums of seed, seed x A, seed x A^2; fathers (3,) the same over all
    ripe ash, by crown area. Ash outside is unselected, A 0 on average. A seedling has half of each parent and a draw of variance h2 / 2."""
    def moments(s):
        m = s[..., 1] / jnp.where(s[..., 0] > 0, s[..., 0], 1.0)
        return m, jnp.maximum(s[..., 2] / jnp.where(s[..., 0] > 0, s[..., 0], 1.0) - m * m, 0.0)
    (m, vm), (f, vf) = moments(mothers), moments(fathers)
    n = jnp.stack([home * (1 - seed_out) * (1 - pollen_out), home * (1 - seed_out) * pollen_out, home * seed_out + outside], -1)
    total = n.sum(-1, keepdims=True)
    n = n / jnp.where(total > 0, total, 1.0)
    mean = jnp.stack([(m + f) / 2, m / 2, 0 * m], -1)
    var = jnp.stack([(vm + vf) / 4 + h2 / 2, (vm + h2) / 4 + h2 / 2, 0 * m + h2], -1)
    return jnp.stack([n, n * mean, n * (var + mean**2)], -1)


def ash_from_pools(sums, u, z):
    """A of new trees (..., M) out of pools (..., 3, 3): the pool by u, then normal with its mean and spread."""
    n = sums[..., 0]
    cum = jnp.cumsum(n, -1)
    g = jnp.minimum((u[..., None] * cum[..., -1:][..., None, :] >= cum[..., None, :]).sum(-1), len(ASH_POOLS) - 1)
    safe = jnp.where(n > 0, n, 1.0)
    mean = sums[..., 1] / safe
    sd = jnp.sqrt(jnp.maximum(sums[..., 2] / safe - mean**2, 0.0))
    return jnp.take_along_axis(mean, g, -1) + jnp.take_along_axis(sd, g, -1) * z


# ---- seed ----------------------------------------------------------------------------------------


@register(
    "seed",
    "per_crown_area",
    traits=("seed_m2", "maturity_yr", "tw_seed", "a_adult"),
    state=("height",),
    src="landsim: seeds per m2 of mature crown; maturity height from maturity_yr on the growth curve",
)
def per_crown_area(h, drv, p):
    """Seeds per stem per year."""
    return p["seed_m2"] * crown_area(h, p) * (h >= p["h_mat"]) * drv["seed_ok"]


# ---- establishment -------------------------------------------------------------------------------


@register(
    "establishment",
    "shared_cap_then_filters",
    traits=("est_max", "lc", "soil_yr"),
    fields=("soil_maturity",),
    src="Huber E1-E6 (shared cap, then filters); landsim seed x light x climate x free space",
)
def shared_cap_then_filters(seed, floor_L, drv, soil_mat, p, cap=EST_CAP, off=frozenset()):
    """seed: seeds per m2, (..., T). Returns recruits per m2 per year, (..., T)."""
    s = p["est_max"] * (1 - jnp.exp(-seed / SEED_HALF))
    tot = s.sum(-1, keepdims=True)
    s = s * jnp.minimum(1.0, cap / jnp.maximum(tot, 1e-30))
    f_light = light_response(floor_L, p["lc"])
    f_soil = 1.0 if "soil" in off else jnp.clip(soil_mat / p["soil_yr"], 0, 1)
    extra = drv.get("f_flood", 1.0) * drv.get("f_base", 1.0)
    return s * f_light * drv["est_ok"] * drv["f_wet"] * f_soil * extra


# ---- disturbance ---------------------------------------------------------------------------------


@register("disturbance", "patch_reset", src="ForClim / Huber: whole-patch disturbance at a return interval")
def patch_reset(interval_yr):
    return 1.0 / interval_yr

# Dead stems, priors pending swarm #53. Diameter at death (cm), then annual
# hazards of standing decay, lying decay and fall. Explicit groups only.
WOOD_EDGES = (10.0, 30.0)
WOOD_RATES = {
    "ash elm beech birch rowan aspen willow white_willow alder lime hazel holly cherry crab_apple hornbeam sycamore": (0.03, 0.06, 0.10),
    "oak yew": (0.01, 0.02, 0.05),
    "pine spruce juniper": (0.02, 0.04, 0.08),
}


def wood_losses(taxa):
    """Annual loss fractions in taxon order, broadcast across diameters."""
    hazards = {name: row for group, row in WOOD_RATES.items() for name in group.split()}
    return -np.expm1(-np.asarray([hazards[name] for name in taxa]).T[..., None])
