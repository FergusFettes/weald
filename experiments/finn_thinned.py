"""Hand sum. Stem wood made for the light caught, by thinning, Finnish pine trials (Saarinen 2022 Tables 1 and 2; 13 years at one trial, 12 at two).
Light caught, mean of start and end, at 0.5 a unit of leaf: by weald's leaf line on the plots' stems, and by the leaf line behind the
0.35 g a MJ, 0.651 + 0.088 x trunk area (librarian). Light cut to 0.74 for cold. Deaths' wood left out."""
from math import exp

YEARS = 37 / 3  # 13 at Palomaki, 12 at Pollari and Vesijako (Saarinen 2020 p. 3, librarian)
SUN = 8.72 * 0.5 * 365.25  # light the leaves can use, MJ/m2 a year (CHELSA V2.1), before any cut for cold
# stems/ha, mean dbh cm, m3/ha, trunk area m2/ha after thinning; the same at the end
ROWS = {
    "control": (1336, 15.4, 224.0, 27.6, 1249, 18.7, 380.3, 37.1),
    "moderate below": (719, 17.6, 148.8, 18.3, 705, 22.2, 291.8, 28.4),
    "moderate above": (955, 15.3, 144.0, 18.5, 915, 19.3, 282.3, 28.3),
    "moderate systematic": (988, 14.8, 141.3, 18.2, 938, 18.8, 267.9, 27.6),
    "intensive below": (292, 19.3, 72.9, 8.9, 287, 26.4, 160.8, 15.9),
    "intensive above": (479, 15.1, 69.1, 9.1, 446, 21.1, 150.5, 16.1),
    "intensive systematic": (522, 14.8, 67.3, 8.7, 466, 20.8, 150.4, 15.9),
}
for name, (n0, d0, v0, g0, n1, d1, v1, g1) in ROWS.items():
    wood = (v1 - v0) / YEARS
    out = [f"{name:21s} wood {wood:4.1f} m3/ha/yr"]
    for line, leaf in (("weald's leaf", [n * 0.51 * d**1.4 / 1e4 for n, d in ((n0, d0), (n1, d1))]), ("source's leaf", [0.651 + 0.088 * g for g in (g0, g1)])):
        caught = sum(1 - exp(-0.5 * x) for x in leaf) / 2
        out.append(f"{line} {leaf[0]:.1f} to {leaf[1]:.1f}, caught {caught:.2f}, {wood * 420e3 / 1e4 / (SUN * 0.74 * caught):.2f} g/MJ")
    print("; ".join(out))
