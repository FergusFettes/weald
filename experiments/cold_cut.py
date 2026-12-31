"""3-PG's temperature rule on monthly mean day-time temperature: the share of the year's light it leaves at the two pine benches.
Nothing at -2 C, best at 20 C, nothing at 40 C (Scots pine, 3-PG thesis p. 19, librarian). Sunshine: CHELSA V2.1 1981-2010.
args: folder of CHELSA V2.1 tasmin_MM.tif and tasmax_MM.tif (0.1 K), or nothing, for the daily range written below."""
import sys
from math import acos, cos, pi, radians, sin, tan
from pathlib import Path

LOW, BEST, TOP = -2.0, 20.0, 40.0
DAYS = (31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
# place: lon, lat, bench's mean, half yearly swing (bench_box), sunshine MJ/m2 a day by month
PLACES = {
    "Rannoch": (-4.4, 56.68, 7.0, 5.8, (1.62, 4.14, 8.08, 12.67, 16.54, 16.65, 15.16, 12.09, 8.06, 4.31, 2.01, 1.06)),
    "Finland": (24.6, 61.8, 4.0, 11.5, (0.8, 2.9, 7.4, 13.4, 18.1, 18.8, 17.9, 13.0, 7.5, 3.1, 1.0, 0.4)),
}


def rule(t):
    return 0.0 if t <= LOW or t >= TOP else (t - LOW) / (BEST - LOW) * ((TOP - t) / (TOP - BEST)) ** ((TOP - BEST) / (BEST - LOW))


def daylight(lat, month):
    dec = 0.409 * sin(2 * pi * (30.4 * month + 15) / 365 - 1.39)
    return 24 / pi * acos(max(-1.0, min(1.0, -tan(radians(lat)) * tan(dec))))


def day_mtclim(mean, span, hours):
    return mean + 0.45 * span / 2  # MT-CLIM: 0.45 of the way from the mean to the high


def day_wave(mean, span, hours):
    a, b = 12 - hours / 2, 12 + hours / 2  # mean over the daylight of a wave that peaks at 14 h
    return mean + span / 2 * (sin(2 * pi * (b - 14) / 24) - sin(2 * pi * (a - 14) / 24)) * 24 / (2 * pi * hours)


def at(folder, lon, lat):
    import rasterio
    out = {}
    for k in ("tasmin", "tasmax"):
        out[k] = []
        for m in range(1, 13):
            with rasterio.open(Path(folder) / f"{k}_{m:02d}.tif") as s:
                b = s.bounds
                if not (b.left < lon < b.right and b.bottom < lat < b.top):
                    return None
                out[k].append(float(next(s.sample([(lon, lat)]))[0]) / 10 - 273.15)
    return out


if __name__ == "__main__":
    for name, (lon, lat, mean, amp, sun) in PLACES.items():
        read = at(sys.argv[1], lon, lat) if len(sys.argv) > 1 else None
        # the bench's yearly wave is coldest at New Year; the measured months are coldest at the end of January
        waves = {w: [mean - amp * cos(2 * pi * (m + o) / 12) for m in range(12)] for w, o in (("bench months", 0.5), ("coldest end of January", -0.5))}
        cases = {(w, f"range {x} C"): (t, [x] * 12) for w, t in waves.items() for x in (7.0, 9.0)}
        if read:
            cases["CHELSA months and range", ""] = ([(a + b) / 2 for a, b in zip(*read.values())], [b - a for a, b in zip(*read.values())])
        light = [s * d for s, d in zip(sun, DAYS)]
        print(name, "sun a day", round(sum(light) / 365.25, 2))
        for label, (t, span) in cases.items():
            left = {w.__name__: round(sum(s * rule(w(t[m], span[m], daylight(lat, m))) for m, s in enumerate(light)) / sum(light), 3) for w in (day_mtclim, day_wave)}
            print("  ", *label, left)
