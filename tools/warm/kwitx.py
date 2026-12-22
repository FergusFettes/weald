"""ForClim kWiTX, the warmest coldest-winter-month a species establishes under (degC), from Huber 2019 ch. 4
Table S1.1 (A. Rudow, expert knowledge). The table's header calls it the minimum; its Fig. S4 caption and ch. 1
Table 1 make it the upper threshold of the minimum winter temperature."""

SRC = "huber2019projections ch. 4 Table S1.1 kWiTX (Rudow, expert knowledge; upper threshold per Fig. S4)"
NONE = 99.0  # no warm limit
KWITX = {
    "Abies alba": 6, "Larix decidua": -1, "Picea abies": -1, "Pinus cembra": -6, "Pinus montana": -3,
    "Pinus sylvestris": 1, "Taxus baccata": 8, "Acer campestre": 8, "Acer platanoides": 10,
    "Acer pseudoplatanus": 8, "Alnus glutinosa": 11, "Alnus incana": 7, "Alnus viridis": -6, "Betula pendula": 9,
    "Carpinus betulus": 9, "Castanea sativa": 10, "Corylus avellana": 9, "Fagus sylvatica": 9,
    "Fraxinus excelsior": 8, "Populus nigra": 12, "Populus tremula": 9, "Quercus petraea": 9,
    "Quercus pubescens": 9, "Quercus robur": 9, "Salix alba": 12, "Sorbus aria": 12, "Sorbus aucuparia": 7,
    "Tilia cordata": 8, "Tilia platyphyllos": 8, "Ulmus glabra": 11,
}
ALIAS = {"Fagus silvatica": "Fagus sylvatica", "Pinus silvestris": "Pinus sylvestris", "Ulmus scabra": "Ulmus glabra"}


def warm_trait(species):
    """{"tcmax_est": (value, src, method)}."""
    sp = ALIAS.get(species, species)
    if sp in KWITX:
        return {"tcmax_est": (float(KWITX[sp]), f"{SRC}: {sp}", "sourced")}
    return {"tcmax_est": (NONE, f"no value: {species} is not in {SRC}; no limit", "prior")}
