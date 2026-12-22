"""ForClim 1994 shade classes kLa (adults) and kLy (saplings), Bugmann 1994 Tab. 3.11 (p. 84), from the transcription
in species.csv (thesis rows)."""

import csv
from pathlib import Path

SRC = "bugmann1994ecology Tab. 3.11 p. 84"
CSV = Path.home() / "tmp/forclim/species.csv"
ALIAS = {"Fagus sylvatica": "Fagus silvatica", "Pinus sylvestris": "Pinus silvestris", "Ulmus glabra": "Ulmus scabra"}
# kLa, kLy of Tab. 3.11 copied here so the builders do not read ~/tmp
KLA = {"Abies alba": (1, 3), "Larix decidua": (9, 8), "Picea abies": (5, 5), "Pinus cembra": (5, 6),
       "Pinus montana": (9, 8), "Pinus silvestris": (9, 7), "Taxus baccata": (3, 4), "Acer campestre": (5, 5),
       "Acer platanoides": (4, 2), "Acer pseudoplatanus": (4, 2), "Alnus glutinosa": (5, 5), "Alnus incana": (7, 6),
       "Alnus viridis": (7, 7), "Betula pendula": (9, 7), "Carpinus betulus": (3, 4), "Castanea sativa": (5, 5),
       "Corylus avellana": (6, 6), "Fagus silvatica": (1, 3), "Fraxinus excelsior": (6, 4), "Populus nigra": (5, 5),
       "Populus tremula": (7, 6), "Quercus petraea": (7, 6), "Quercus pubescens": (7, 7), "Quercus robur": (9, 7),
       "Salix alba": (5, 5), "Sorbus aria": (7, 6), "Sorbus aucuparia": (7, 6), "Tilia cordata": (5, 5),
       "Tilia platyphyllos": (3, 4), "Ulmus scabra": (3, 4)}


def kla_traits(species, prior_as=None, note=None):
    """{"kla94": ..., "kly94": ...} as (value, src, method); prior_as: a thesis species to borrow from."""
    sp = ALIAS.get(species, species)
    if sp in KLA:
        la, ly = KLA[sp]
        src, m = f"{SRC}: {sp}", "sourced"
    else:
        la, ly = KLA[ALIAS.get(prior_as, prior_as)]
        src, m = f"prior: {note or f'as {prior_as}'}; {SRC}", "prior"
    return {"kla94": (float(la), src, m), "kly94": (float(ly), src, m)}
