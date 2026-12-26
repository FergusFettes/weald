"""Convert landsim's priors/taxa.yaml into weald's trait format (value, unit, src, method).

Each landsim taxon carries one free-text `src` of '; '-separated segments, each naming the traits it
covers then the source ("tol/wl niinemets2006tolerance"). A trait takes the text of the segment that
names it; a trait no segment names, or a segment that says prior, is method: prior.

    uv run tools/convert_landsim_taxa.py LANDSIM_DIR/priors/taxa.yaml > src/weald/taxa/data/british15.yaml
"""

import re
import sys

import yaml

UNITS = {
    "tcmin_est": "degC", "tcmin_surv": "degC", "gdd5min_est": "degC d", "twmin_est": "degC",
    "tw_seed": "degC", "alpha_min": "AET/PET", "wet": "-1..1", "wl_tol": "0..1", "shade_tol": "0..1",
    "lc": "fraction of open light", "cast": "fraction transmitted", "max_age": "yr", "maturity_yr": "yr",
    "canopy_yr": "yr", "seed_m2": "seeds m-2 crown yr-1", "est_max": "saplings m-2 yr-1",
    "disp_m": "m", "a_adult": "m2", "soil_yr": "yr", "agent": "", "stratum": "", "h_max": "m",
    "root_depth": "m", "ellenberg_r": "1..9", "kdrtol": "1 - AET/PET", "kddmin": "degC d above 5.5 C",
}
RENAME = {"tol": "shade_tol"}
ALIASES = {
    "a_adult": ["a_adult"], "canopy_yr": ["canopy_yr"], "tol": ["shade_tol"], "wl": ["wl_tol"],
    "wl_tol": ["wl_tol"], "cast": ["cast"], "lc": ["lc"], "max_age": ["max_age"],
    "seed": ["seed_m2"], "seed_m2": ["seed_m2"], "maturity": ["maturity_yr"],
    "maturity_yr": ["maturity_yr"], "disp": ["disp_m"], "disp_m": ["disp_m"],
    "tw_seed": ["tw_seed"], "gdd5min": ["gdd5min_est"], "gdd5min_est": ["gdd5min_est"],
    "niche": ["tcmin_est", "tcmin_surv", "gdd5min_est", "twmin_est", "alpha_min"],
    "tcmin_est": ["tcmin_est"], "surv": ["tcmin_surv"], "twmin_est": ["twmin_est"],
    "alpha_min": ["alpha_min"], "wet": ["wet"], "stratum": ["stratum"], "agent": ["agent"],
    "soil_yr": ["soil_yr"], "est_max": ["est_max"], "tol/wl": ["shade_tol", "wl_tol"],
}
# File-header sources that apply to every taxon (landsim priors/taxa.yaml comments).
HEADER = {
    "est_max": ("lpjguess2026europeins shade class (0.2 intolerant, 0.15 intermediate, 0.05 tolerant)", "derived"),
    "alpha_min": ("prior: LPJ-GUESS drought_tolerance, an establishment gate on the growing-season (T > 5 C) "
                  "mean of upper-layer (0-0.5 m) soil water as a fraction of AWC (soilwater.cpp awcont, "
                  "vegdynam.cpp establish); weald applies it to growing-season min(1, supply/PET)", "prior"),
}
# Maximum height: not in landsim. Values are priors from general silvicultural knowledge.
H_MAX = {"birch": 25, "pine": 30, "hazel": 8, "oak": 35, "elm": 35, "alder": 25, "lime": 35,
         "ash": 35, "beech": 40, "willow": 12, "juniper": 6, "aspen": 25, "yew": 18, "holly": 12,
         "rowan": 15}


def split_top(src: str):
    """Split on '; ' or '. ' outside parentheses."""
    out, depth, cur, i = [], 0, "", 0
    while i < len(src):
        c = src[i]
        depth += (c == "(") - (c == ")")
        if depth == 0 and src[i : i + 2] in ("; ", ". "):
            out.append(cur)
            cur, i = "", i + 2
            continue
        cur += c
        i += 1
    return out + [cur]

# Rooting depth reached on deep, free-draining soil. Priors, ordered after the root-system types
# (tap, heart, sinker) in Koestler, Brueckner and Bibelriether 1968; values not checked against it.
# Rooting depth: median of the maximum rooting depth (Dr) of individuals >= 2 m tall or of unrecorded
# height in RSIP (Tumber-Davila et al. 2022, Harvard Forest HF426, hf426-01-rsip.csv). (value, n, note)
ROOT_DEPTH = {
    "birch": (1.15, 11, "B. pendula, pubescens, verrucosa, odorata"), "pine": (1.96, 18, "P. sylvestris"),
    "hazel": (3.35, 2, "C. avellana"), "oak": (1.86, 26, "Q. robur, petraea"), "elm": (1.60, 2, "U. glabra"),
    "alder": (2.09, 6, "A. glutinosa"), "lime": (2.86, 2, "T. cordata"), "ash": (1.12, 3, "F. excelsior"),
    "beech": (1.05, 11, "F. sylvatica"), "willow": (2.49, 1, "S. caprea"), "juniper": (1.76, 6, "J. communis"),
    "aspen": (1.82, 4, "P. tremula"), "yew": (1.52, 4, "T. baccata"), "holly": (0.91, 1, "I. aquifolium"),
    "rowan": (1.58, 2, "S. aucuparia"),
}


def root_src(name):
    v, n, sp = ROOT_DEPTH[name]
    return f"tumberdavila2022rsip (HF426): median max rooting depth, {sp}, n = {n} plants >= 2 m"


# ForClim drought tolerance kDrTol, the largest drought index 1 - AET/PET a taxon tolerates: revised values
# from expert judgement (A. Rudow) in huber2019projections ch. 4 Table S1.1. Taxa not in the table are
# priors placed by their Niinemets & Valladares drought score (as transcribed in landsim
# wiki/tree-theory/03-parameter-table.md) next to the nearest tabled species.
KDRTOL_SRC = "huber2019projections ch. 4 Table S1.1 (expert judgement, A. Rudow)"
KDRTOL = {
    "birch": (0.25, "Betula pendula"), "pine": (0.37, "Pinus sylvestris"), "hazel": (0.33, "Corylus avellana"),
    "oak": (0.25, "Quercus robur; Q. petraea is 0.33"), "elm": (0.16, "Ulmus glabra"),
    "alder": (0.08, "Alnus glutinosa"), "lime": (0.33, "Tilia cordata"), "ash": (0.25, "Fraxinus excelsior"),
    "beech": (0.25, "Fagus sylvatica"), "aspen": (0.25, "Populus tremula"), "yew": (0.30, "Taxus baccata"),
    "rowan": (0.25, "Sorbus aucuparia"),
}
# ForClim minimum degree-day sum kDDMin (base 5.5 C), same table.
KDDMIN = {
    "birch": (425, "Betula pendula"), "pine": (500, "Pinus sylvestris"), "hazel": (850, "Corylus avellana"),
    "oak": (1050, "Quercus robur; Q. petraea is 950"), "elm": (850, "Ulmus glabra"), "alder": (750, "Alnus glutinosa"),
    "lime": (750, "Tilia cordata"), "ash": (850, "Fraxinus excelsior"), "beech": (850, "Fagus sylvatica"),
    "aspen": (425, "Populus tremula"), "yew": (1050, "Taxus baccata"), "rowan": (500, "Sorbus aucuparia"),
}
KDRTOL_PRIOR = {
    "juniper": (0.37, "prior: drought score 4.41, above Pinus sylvestris (4.34, kDrTol 0.37); range 0.33-0.45"),
    "holly": (0.33, "prior: drought score 3.04, as Corylus avellana (3.04, 0.33); range 0.25-0.37"),
    "willow": (0.16, "prior (Salix caprea): drought score 2.24, between Alnus glutinosa (2.22, 0.08) and "
                     "Ulmus glabra (2.41, 0.16); range 0.08-0.25"),
}


# British Ellenberg R, copied from landsim trees/model.py ELLENBERG_R (PLANTATT, hill2004plantatt).
ELLENBERG_R = {"birch": 4, "pine": 2, "hazel": 6, "oak": 4, "elm": 7, "alder": 6, "lime": 6, "ash": 7,
               "beech": 5, "willow": 6, "juniper": 5, "aspen": 5, "yew": 7, "holly": 5, "rowan": 3}
ELLENBERG_SRC = {"oak": "hill2004plantatt (robur 5, petraea 3; landsim used 4)",
                 "willow": "hill2004plantatt (S. cinerea)"}


def segments(src: str):
    for seg in split_top(src):
        words = seg.split(" ")
        traits, i = [], 0
        while i < len(words):
            toks = [t for t in re.split(r"[,/]", words[i]) if t]
            hit = [ALIASES.get(t) for t in toks]
            if toks and all(hit):
                traits += [x for h in hit for x in h]
                i += 1
            else:
                break
        if traits:
            yield traits, " ".join(words[i:]).strip()


def convert(name: str, t: dict) -> dict:
    found = {}
    for traits, text in segments(t["src"]):
        for tr in traits:
            found[tr] = text  # later segments refine earlier ones (gdd5min after niche)
    out = {}
    for k, v in t.items():
        if k == "src":
            continue
        k = RENAME.get(k, k)
        text = found.get(k)
        if text is None and k in HEADER:
            text, method = HEADER[k]
        elif text is None:
            text, method = "prior", "prior"
        else:
            method = "prior" if re.search(r"\bprior\b", text) or text == "" else "sourced"
            text = text or "prior"
        if k == "alpha_min":  # the value comes from europe.ins, its meaning does not carry over
            where = f"; value: {text}" if method == "sourced" else ""
            text, method = HEADER[k][0] + where, "prior"
        out[k] = {"value": v, "unit": UNITS[k], "src": text, "method": method}
    out["h_max"] = {"value": H_MAX[name], "unit": "m", "src": "prior", "method": "prior"}
    out["root_depth"] = {"value": ROOT_DEPTH[name][0], "unit": "m", "src": root_src(name), "method": "sourced"}
    out["ellenberg_r"] = {"value": ELLENBERG_R[name], "unit": "1..9",
                          "src": ELLENBERG_SRC.get(name, "hill2004plantatt"), "method": "sourced"}
    if name in KDDMIN:
        v, sp = KDDMIN[name]
        out["kddmin"] = {"value": v, "unit": UNITS["kddmin"], "src": f"{KDRTOL_SRC}: {sp}", "method": "sourced"}
    else:
        out["kddmin"] = {"value": t["gdd5min_est"], "unit": UNITS["kddmin"], "method": "prior",
                         "src": "prior: not in the table; gdd5min_est carried over (base 5 C, not 5.5 C)"}
    if name in KDRTOL:
        v, sp = KDRTOL[name]
        out["kdrtol"] = {"value": v, "unit": UNITS["kdrtol"], "src": f"{KDRTOL_SRC}: {sp}", "method": "sourced"}
    else:
        v, why = KDRTOL_PRIOR[name]
        out["kdrtol"] = {"value": v, "unit": UNITS["kdrtol"], "src": why, "method": "prior"}
    return out


def main(path):
    taxa = yaml.safe_load(open(path))["taxa"]
    lib = {"library": "british15", "from": "landsim priors/taxa.yaml (21 Dec 2026)",
           "taxa": {n: {"landsim_src": t["src"], "traits": convert(n, t)} for n, t in taxa.items()}}
    yaml.safe_dump(lib, sys.stdout, sort_keys=False, width=200, allow_unicode=True)


if __name__ == "__main__":
    main(sys.argv[1])
