"""Build tools/swiss/swiss30.yaml, weald's taxon library for the 30 species of the TreeMig template (TreePars2.txt).

Values copied from the file are `sourced` (treemig2022template). The rest are `derived` from those values by a stated
rule, or `prior`. kLa below is the adult light class kligha, 1 tolerant .. 9 intolerant; klighs is the sapling class.

uv run python -I tools/swiss/build_library.py <TreePars2.txt> tools/swiss/swiss30.yaml
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "canopy"))
from traits import UNITS, canopy_traits, fol94_traits  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fire"))
import fire_traits as fire  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "warm"))
from kwitx import warm_trait  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "forclim"))
from b94_traits import kla_traits  # noqa: E402

FIX = {"Fagus silvatica": "Fagus sylvatica", "Pinus silvestris": "Pinus sylvestris", "Ulmus scabra": "Ulmus glabra"}


def leaf_type(name):
    genus = name.split()[0]
    if genus in ("Picea", "Abies"):
        return "spruce", None
    if genus == "Taxus":
        return "spruce", "as Picea abies (evergreen conifer)"
    if genus == "Pinus":
        return "pine", None
    if genus == "Larix":
        return "larch", None
    return "broad", None

SRC = "treemig2022template"
H0 = 1.3


def trait(value, unit, src, method):
    return {"value": value, "unit": unit, "src": src, "method": method}


def taxon(r):
    f = {k: r[k] for k in r}
    num = lambda k: float(f[k])  # noqa: E731
    name = f["Name"].replace("_", " ")
    hm, kla, kls = num("kHMax"), num("kligha"), num("klighs")
    wit = num("kWiT")
    a_adult = 40.0 if hm >= 20 else 15.0
    canopy_yr = 30.0
    ht = min(15.0, 0.8 * hm)
    r_log = math.log((hm / H0 - 1) / (hm / ht - 1)) / canopy_yr
    minmat = min(num("minmat"), 0.89 * hm)
    mat_yr = max(math.log((hm / H0 - 1) / (hm / max(minmat, H0 + 0.01) - 1)) / r_log, 1.0)
    s = f"{SRC} ({name})"
    return {
        "h_max": trait(hm, "m", f"{s} kHMax", "sourced"),
        "d_max": trait(num("kDMax"), "cm", f"{s} kDMax", "sourced"),
        "max_age": trait(num("kAMax"), "yr", f"{s} kAMax", "sourced"),
        "kddmin": trait(num("kDDMin"), "degC d above 5.5 C", f"{s} kDDMin", "sourced"),
        "gdd5min_est": trait(num("kDDMin"), "degC d", f"{s} kDDMin (read only under gdd_scale lpjguess)", "derived"),
        "kdrtol": trait(num("kDrT"), "1 - AET/PET", f"{s} kDrT", "sourced"),
        "alpha_min": trait(round(1 - num("kDrT"), 3), "AET/PET", f"1 - kDrT ({s})", "derived"),
        "tcmin_est": trait(-60.0 if wit <= -99 else wit, "degC", f"{s} kWiT (-999: no limit, -60)", "sourced"),
        "tcmin_surv": trait(-60.0, "degC", "prior: ForClim has no frost mortality", "prior"),
        "twmin_est": trait(0.0, "degC", "prior: no warmth limit (ForClim has none)", "prior"),
        "tw_seed": trait(0.0, "degC", "prior: no seed-set limit", "prior"),
        "kligha": trait(kla, "1 tolerant..9 intolerant", f"{s} kligha", "sourced"),
        "shade_tol": trait(round((9 - kla) / 8, 3), "0..1", f"(9 - kligha) / 8 ({s})", "derived"),
        "lc": trait(round(0.04 + 0.04 * (kla - 1), 3), "fraction of open light",
                    "0.04 + 0.04 (kligha - 1): british15 spans 0.04 (beech, class 1) to 0.4 (birch, 9)", "derived"),
        "cast": trait(round(0.05 + 0.07 * (kla - 1), 3), "fraction transmitted",
                      "0.05 + 0.07 (kligha - 1): british15 spans 0.05 (beech, yew) to 0.6-0.7 (birch, juniper)", "derived"),
        "est_max": trait(0.05 if kls <= 3 else (0.15 if kls <= 6 else 0.2), "saplings m-2 yr-1",
                         f"sapling class klighs {kls:g} in british15's three shade groups ({s})", "derived"),
        "a_adult": trait(a_adult, "m2", "prior: 40 for h_max >= 20 m, else 15", "prior"),
        "seed_m2": trait(round(num("maxseed") / a_adult, 1), "seeds m-2 crown yr-1", f"{s} maxseed / a_adult", "derived"),
        "disp_m": trait(num("alfa1"), "m", f"{s} alfa1", "sourced"),
        "canopy_yr": trait(canopy_yr, "yr", "prior: unused by growth_state diameter with kg_rule g1", "prior"),
        "maturity_yr": trait(round(mat_yr, 1), "yr", f"years to {s} minmat on the canopy_yr height curve", "derived"),
        "root_depth": trait(1.5, "m", "prior", "prior"),
        "ellenberg_r": trait(5.0, "1..9", "prior: neutral at base status 0.5", "prior"),
        "wl_tol": trait(0.3, "0..1", "prior", "prior"),
        "wet": trait(0.0, "-1..1", "prior", "prior"),
        "soil_yr": trait(100.0, "yr", "prior", "prior"),
        "agent": trait("wind" if num("alfa1") >= 100 else "animal", "", f"alfa1 >= 100 m ({s})", "derived"),
        "stratum": trait("canopy" if hm >= 15 else "understorey", "", "h_max >= 15 m", "derived"),
        **canopy(name),
    }


def canopy(name):
    sp = FIX.get(name, name)
    ft, prior = leaf_type(sp)
    out = {k: trait(v, UNITS[k], src, m) for k, (v, src, m) in canopy_traits(sp, ft, None, prior).items()}
    needle = sp.split()[0] in fire.NEEDLE_GENERA
    out |= {k: trait(v, UNITS[k], src, m) for k, (v, src, m) in fol94_traits(sp, needle).items()}
    out |= {k: trait(v, "degC", src, m) for k, (v, src, m) in warm_trait(sp).items()}
    out |= {k: trait(v, "1 tolerant..9 intolerant", src, m) for k, (v, src, m) in kla_traits(sp).items()}
    return out | {k: trait(v, fire.UNITS[k], src, m) for k, (v, src, m) in fire.fire_traits(needle).items()}


def main(src, dst):
    import yaml

    with open(src, newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    lib = {"library": "swiss30",
           "from": "TreeMig template species file TreePars2.txt (30 central European species); see tools/swiss/build_library.py",
           "taxa": {r["Name"].lower(): {"traits": taxon(r)} for r in rows if r.get("Name")}}
    with open(dst, "w") as fh:
        yaml.safe_dump(lib, fh, sort_keys=False, width=120)
    print(f"{len(lib['taxa'])} taxa -> {dst}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
