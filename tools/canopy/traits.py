"""Crown projection area (Pretzsch 2014 via Huber 2019 ch. 3 Table S4) and ForClim foliage (Huber 2019 ch. 1 Table 1;
Wehrli et al. 2007 Table 2) traits, by species group, for the canopy options. Used by the library builders and run
once to add them to british15.yaml and riparian.yaml.

uv run python tools/canopy/traits.py
"""

from pathlib import Path

S4 = "huber2019projections ch. 3 Table S4 p. 189 (Pretzsch 2014)"
T1 = "huber2019projections ch. 1 Table 1 (ForClim defaults)"
W7 = "wehrli2007establishment Table 2"
# cpa = exp(a) dbh^b, L1 standard regression, L2 95% regression
CPA = {
    "Abies alba": (0.23, 0.84, 0.87, 0.85), "Larix decidua": (-2.01, 1.40, -0.92, 1.28),
    "Picea abies": (-0.86, 1.05, -0.2, 1.01), "Pinus cembra": (-0.86, 1.05, -0.2, 1.01),
    "Pinus montana": (-0.86, 1.05, -0.92, 1.28), "Pinus sylvestris": (-2.23, 1.48, -0.92, 1.28),
    "Taxus baccata": (-2.23, 1.48, 0.87, 0.85), "Acer pseudoplatanus": (-1.79, 1.49, 0.26, 1.07),
    "Alnus glutinosa": (-1.62, 1.37, 0.26, 1.07), "Alnus incana": (-1.62, 1.37, 0.26, 1.07),
    "Alnus viridis": (-1.62, 1.37, 0.26, 1.07), "Betula pendula": (-0.80, 1.15, 0.26, 1.07),
    "Sorbus aucuparia": (-0.80, 1.15, 0.26, 1.07), "Carpinus betulus": (-0.03, 1.11, 1.24, 0.92),
    "Castanea sativa": (-2.63, 1.69, 0.26, 1.07), "Fagus sylvatica": (0.36, 0.98, 1.24, 0.92),
    "Fraxinus excelsior": (-2.71, 1.70, 0.26, 1.07), "Populus nigra": (-2.71, 1.70, 0.26, 1.07),
    "Ulmus glabra": (-2.71, 1.70, 0.26, 1.07), "Quercus petraea": (-2.63, 1.69, -1.54, 1.55),
    "Quercus robur": (-2.63, 1.69, -1.54, 1.55), "Quercus pubescens": (0.36, 0.98, -1.54, 1.55),
    "Salix alba": (-0.03, 1.11, 0.26, 1.07), "Tilia cordata": (0.36, 0.98, 1.24, 0.92),
    "Tilia platyphyllos": (-2.71, 1.70, 1.24, 0.92), "Acer campestre": (0.36, 0.98, 0.26, 1.07),
    "Acer platanoides": (0.36, 0.98, 0.26, 1.07), "Populus tremula": (0.36, 0.98, 0.26, 1.07),
    "Sorbus aria": (0.36, 0.98, 0.26, 1.07), "Corylus avellana": (0.36, 0.98, 0.26, 1.07),
}
# kA1max, kA1min, kA2, kC1, kC2 by leaf type
FOL = {
    "broad": ((0.1084, 0.025, 1.7, 0.35, 12.0), f"{T1} (broadleaves); {W7} group b"),
    "pine": ((0.3464, 0.071, 1.4, 0.45, 6.0), f"{T1} (Pinus sylvestris); {W7} group c"),
    "spruce": ((0.534, 0.09, 1.5, 0.45, 6.0), f"{T1} (Picea abies); {W7} group d"),
    "larch": ((0.221, 0.048, 1.4, 0.45, 6.0), f"{W7} group a; kC1, kC2 as pine (prior)"),
    "evergreen broad": ((0.254, 0.034, 1.57, 0.55, 5.5), f"{T1} (Quercus ilex)"),
}
FOL_NAMES = ("fol_a1max", "fol_a1min", "fol_a2", "fol_c1", "fol_c2")
B94 = "bugmann1994ecology Tab. A-3 p. 202 (mean curve)"
# Bugmann 1994 Tab. A-3 groups: kA1, kA2 (foliage wet weight, kg, from dbh, cm)
FOL94 = {"spruce": (0.23, 1.56, "Abies alba, Picea, P. cembra, P. montana"), "pine": (0.17, 1.40, "Pinus sylvestris"),
         "broad": (0.06, 1.70, "Fagus sylvatica, Quercus spp."), "larch": (0.10, 1.43, "Larix decidua"),
         "low": (0.08, 1.43, "Betula, Salix; set by hand, no data")}
FOL94_GENERA = {"Abies": "spruce", "Picea": "spruce", "Pinus": "pine", "Larix": "larch", "Fagus": "broad",
                "Quercus": "broad", "Betula": "low", "Salix": "low"}


def fol94_traits(species, conifer):
    """fol94_a1, fol94_a2 from the Tab. A-3 group of the genus; other genera prior by leaf type."""
    genus = species.split()[0]
    g = FOL94_GENERA.get(genus)
    if g == "pine" and species not in ("Pinus sylvestris",):
        g = "spruce"
    if g is None:
        g, note = ("spruce", "conifer") if conifer else ("broad", "broadleaf")
        src, m = f"prior: as the {note} group ({FOL94[g][2]}); {B94}", "prior"
    else:
        src, m = f"{B94}: {FOL94[g][2]}", "sourced"
    return {"fol94_a1": (FOL94[g][0], src, m), "fol94_a2": (FOL94[g][1], src, m)}
CPA_NAMES = ("cpa_a1", "cpa_b1", "cpa_a2", "cpa_b2")
UNITS = {"fol94_a1": "kg cm^-a2", "fol94_a2": "-", "cpa_a1": "ln m2", "cpa_b1": "-", "cpa_a2": "ln m2", "cpa_b2": "-", "fol_a1max": "kg cm^-a2",
         "fol_a1min": "kg cm^-a2", "fol_a2": "-", "fol_c1": "dry/fresh", "fol_c2": "m2 kg-1"}


def canopy_traits(cpa_species, fol_type, cpa_prior=None, fol_prior=None):
    """{trait: (value, src, method)}. cpa_prior / fol_prior: a note when the value is borrowed from another species."""
    a1, b1, a2, b2 = CPA[cpa_species]
    src = f"{S4}: {cpa_species}"
    out = {k: (v, f"prior: {cpa_prior}; {src}" if cpa_prior else src, "prior" if cpa_prior else "sourced")
           for k, v in zip(CPA_NAMES, (a1, b1, a2, b2))}
    vals, fsrc = FOL[fol_type]
    out |= {k: (v, f"prior: {fol_prior}; {fsrc}" if fol_prior else fsrc, "prior" if fol_prior else "sourced")
            for k, v in zip(FOL_NAMES, vals)}
    return out


BRITISH = {
    "birch": ("Betula pendula", "broad", None, None), "pine": ("Pinus sylvestris", "pine", None, None),
    "hazel": ("Corylus avellana", "broad", None, None), "oak": ("Quercus robur", "broad", None, None),
    "elm": ("Ulmus glabra", "broad", None, None), "alder": ("Alnus glutinosa", "broad", None, None),
    "lime": ("Tilia cordata", "broad", None, None), "ash": ("Fraxinus excelsior", "broad", None, None),
    "beech": ("Fagus sylvatica", "broad", None, None), "willow": ("Salix alba", "broad", "as Salix alba", None),
    "juniper": ("Pinus sylvestris", "pine", "as Pinus sylvestris", "as Pinus sylvestris"),
    "aspen": ("Populus tremula", "broad", None, None),
    "yew": ("Taxus baccata", "spruce", None, "as Picea abies (evergreen conifer)"),
    "holly": ("Corylus avellana", "evergreen broad", "as the generic broadleaf group",
              "as Quercus ilex (evergreen broadleaf)"),
    "rowan": ("Sorbus aucuparia", "broad", None, None), "white_willow": ("Salix alba", "broad", None, None),
}


def main():
    data = Path(__file__).resolve().parents[2] / "src/weald/taxa/data"
    p = data / "british15.yaml"
    lines = p.read_text().split("\n")
    out, cur = [], None
    names = [n for n in BRITISH if n != "white_willow"]

    def block(name):
        tr = canopy_traits(*BRITISH[name])
        return [s for k, (v, src, m) in tr.items()
                for s in (f"      {k}:", f"        value: {v}", f"        unit: '{UNITS[k]}'", f"        src: '{src}'",
                          f"        method: {m}")]
    for ln in lines:
        if ln.startswith("  ") and not ln.startswith("   ") and ln.rstrip().endswith(":") and ln.strip()[:-1] in names:
            if cur:
                out.extend(block(cur))
            cur = ln.strip()[:-1]
        out.append(ln)
    while out and out[-1] == "":
        out.pop()
    out.extend(block(cur))
    p.write_text("\n".join(out) + "\n")
    r = data / "riparian.yaml"
    tr = canopy_traits(*BRITISH["white_willow"])
    add = "".join(f"      {k}: {{value: {v}, unit: '{UNITS[k]}', src: '{src}', method: {m}}}\n" for k, (v, src, m) in tr.items())
    r.write_text(r.read_text().rstrip("\n") + "\n" + add)
    import yaml
    c = data / "trait_classes.yaml"
    head = c.read_text().split("\n", 2)[:2]
    tc = yaml.safe_load(c.read_text())
    for name, args in BRITISH.items():
        for k, (v, src, m) in canopy_traits(*args).items():
            if m == "sourced":
                note = ("Pretzsch 2014 crown projection allometry via Huber 2019 Table S4" if k.startswith("cpa")
                        else "ForClim foliage allometry by leaf type")
                tc.setdefault(name, {})[k] = {"class": "published", "note": note}
    c.write_text("\n".join(head) + "\n" + yaml.safe_dump(tc, sort_keys=False, width=120))


if __name__ == "__main__":
    main()
