"""Convert landsim's priors/taxa.yaml into weald's trait format (value, unit, src, method).

Each landsim taxon carries one free-text `src` of '; '-separated segments, each naming the traits it
covers then the source ("tol/wl niinemets2006tolerance"). A trait takes the text of the segment that
names it; a trait no segment names, or a segment that says prior, is method: prior.

    uv run tools/convert_landsim_taxa.py taxa.yaml > src/weald/taxa/data/british15.yaml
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
    "root_depth": "m", "ellenberg_r": "1..9",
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
    "alpha_min": ("prior: LPJ-GUESS drought_tolerance reinterpreted as AET/PET", "prior"),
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
ROOT_DEPTH = {"birch": 1.5, "pine": 2.0, "hazel": 1.2, "oak": 2.5, "elm": 2.0, "alder": 1.5, "lime": 2.0,
              "ash": 1.8, "beech": 1.2, "willow": 1.0, "juniper": 1.5, "aspen": 1.5, "yew": 1.2, "holly": 1.0,
              "rowan": 1.2}
ROOT_SRC = "prior: after root-system types in Koestler et al. 1968, values not checked"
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
        out[k] = {"value": v, "unit": UNITS[k], "src": text, "method": method}
    out["h_max"] = {"value": H_MAX[name], "unit": "m", "src": "prior", "method": "prior"}
    out["root_depth"] = {"value": ROOT_DEPTH[name], "unit": "m", "src": ROOT_SRC, "method": "prior"}
    out["ellenberg_r"] = {"value": ELLENBERG_R[name], "unit": "1..9",
                          "src": ELLENBERG_SRC.get(name, "hill2004plantatt"), "method": "sourced"}
    return out


def main(path):
    taxa = yaml.safe_load(open(path))["taxa"]
    lib = {"library": "british15", "from": "landsim priors/taxa.yaml (21 Dec 2026)",
           "taxa": {n: {"landsim_src": t["src"], "traits": convert(n, t)} for n, t in taxa.items()}}
    yaml.safe_dump(lib, sys.stdout, sort_keys=False, width=200, allow_unicode=True)


if __name__ == "__main__":
    main(sys.argv[1])
