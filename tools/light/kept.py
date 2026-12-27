"""Floor light of a pure stand under two canopy rules, frozen for the kept light test: no growth, no model state.
Stems = basal area / area of one stem; the diameter is taken as given, not through height.

floor_light_default:    weald's canopy, stems x crown area (ca_coef D^1.5) x LAI_CROWN x k_ext, Beer-Lambert to the floor.
floor_light_candidate1: Bugmann 1994 eqs. 3.18-3.21, double-sided foliage kC2 kA1 D^kA2 per stem, light exp(-kLAtt x foliage).

Traits are frozen from weald's libraries (british15, british_more, riparian) at the commit that added this file; spruce, which came later, at 8955224.
"""

import math

LAI_CROWN = 3.0
K_LATT = 0.25

# taxon: (ca_coef m2/cm^1.5, k_ext, kC2, kA1, kA2)
TRAITS = {
    "birch": (0.11821697023498054, 0.10216512475319814, 12.0, 0.08, 1.43),
    "pine": (0.10077224604325748, 0.183258146374831, 6.0, 0.17, 1.4),
    "hazel": (0.36697422033162114, 0.2772588722239781, 12.0, 0.06, 1.7),
    "oak": (0.17743671034135494, 0.24079456086518722, 12.0, 0.06, 1.7),
    "elm": (0.11829114022756995, 0.32188758248682003, 12.0, 0.06, 1.7),
    "alder": (0.11821697023498054, 0.2772588722239781, 12.0, 0.06, 1.7),
    "lime": (0.13800633026549827, 0.4605170185988091, 12.0, 0.06, 1.7),
    "ash": (0.08871835517067747, 0.183258146374831, 12.0, 0.06, 1.7),
    "beech": (0.08783343046145407, 0.5991464547107982, 12.0, 0.06, 1.7),
    "willow": (0.17407630265006915, 0.10216512475319814, 12.0, 0.08, 1.43),
    "juniper": (0.2184259244878235, 0.0713349887877465, 6.0, 0.23, 1.56),
    "aspen": (0.08444069302498611, 0.13862943611198905, 12.0, 0.06, 1.7),
    "yew": (0.11586836922177479, 0.5991464547107982, 6.0, 0.23, 1.56),
    "holly": (0.11605086843337943, 0.37942399697717627, 5.5, 0.06, 1.7),
    "rowan": (0.07092122786287378, 0.13862943611198905, 12.0, 0.06, 1.7),
    "sycamore": (0.08871835517067747, 0.183258146374831, 12.0, 0.06, 1.7),
    "hornbeam": (0.20881383590908, 0.4605170185988091, 12.0, 0.06, 1.7),
    "cherry": (0.15199324744497497, 0.183258146374831, 12.0, 0.06, 1.7),
    "crab_apple": (0.1448950137455107, 0.13862943611198905, 12.0, 0.06, 1.7),
    "white_willow": (0.10132883162998332, 0.13862943611198905, 12.0, 0.08, 1.43),
    "spruce": (0.033945179049628287, 0.183258146374831, 6.0, 0.23, 1.56),
}


def _stems(taxon, ba, dbh):
    if taxon not in TRAITS:
        raise KeyError(f"no numbers for taxon {taxon!r}")
    if ba < 0 or dbh <= 0:
        raise ValueError("basal area >= 0 and dbh > 0")
    return ba / (math.pi / 4 * (dbh / 100) ** 2) / 1e4, TRAITS[taxon]  # stems per m2


def floor_light_default(taxon, basal_area_m2_ha, dbh_cm):
    """Share of open light at the floor under weald's present canopy."""
    n, (coef, k, *_) = _stems(taxon, basal_area_m2_ha, dbh_cm)
    return math.exp(-n * coef * dbh_cm**1.5 * LAI_CROWN * k)


def floor_light_candidate1(taxon, basal_area_m2_ha, dbh_cm):
    """Share of open light at the floor under candidate-1's canopy (ForClim 1994 foliage)."""
    n, (_, _, c2, a1, a2) = _stems(taxon, basal_area_m2_ha, dbh_cm)
    return math.exp(-K_LATT * n * c2 * a1 * dbh_cm**a2)
