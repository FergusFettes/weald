"""Hand sum. Stem wood made for the light caught, by thinning, Finnish pine trials (Saarinen 2022 Tables 1 and 2, 13 years).
Light caught: weald's own leaf line on the plots' stems at 0.5 a unit of leaf, mean of start and end. Deaths' wood left out."""
from math import exp

SUN = 8.72 * 0.5 * 365.25  # light the leaves can use, MJ/m2 a year (CHELSA V2.1), before any cut for cold
# stems/ha, mean dbh cm, m3/ha after thinning; the same 13 years on
ROWS = {
    "unthinned": (1336, 15.4, 224.0, 1249, 18.7, 380.3),
    "moderate below": (719, 17.6, 148.8, 705, 22.2, 291.8),
    "moderate above": (955, 15.3, 144.0, 915, 19.3, 282.3),
    "moderate systematic": (988, 14.8, 141.3, 938, 18.8, 267.9),
    "intensive below": (292, 19.3, 72.9, 287, 26.4, 160.8),
    "intensive above": (479, 15.1, 69.1, 446, 21.1, 150.5),
    "intensive systematic": (522, 14.8, 67.3, 466, 20.8, 150.4),
}
for name, (n0, d0, v0, n1, d1, v1) in ROWS.items():
    caught = [1 - exp(-0.5 * n * 0.51 * d**1.4 / 1e4) for n, d in ((n0, d0), (n1, d1))]
    share, wood = sum(caught) / 2, (v1 - v0) / 13
    use = wood * 420e3 / 1e4 / (SUN * share)
    print(f"{name:21s} caught {caught[0]:.2f} to {caught[1]:.2f}  wood {wood:.1f} m3/ha/yr  {use:.2f} g/MJ, {use / 0.72:.2f} on light cut for cold")
