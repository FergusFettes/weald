"""3-PG's temperature rule on monthly mean day-time temperature: the share of the year's light it leaves at the two pine benches.
Nothing at -2 C, best at 20 C, nothing at 40 C (Scots pine, 3-PG thesis p. 19, librarian). Sunshine: CHELSA V2.1 1981-2010.
The thesis's own day-time mean stood 1.1 C over the 24-hour mean across the year (Table 1, librarian)."""
from math import acos, cos, pi, radians, sin, tan

LOW, BEST, TOP = -2.0, 20.0, 40.0
DAYS = (31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
# place: lon, lat, bench's mean, half yearly swing (bench_box), sunshine MJ/m2 a day by month
PLACES = {
    "Rannoch": (-4.4, 56.68, 7.0, 5.8, (1.62, 4.14, 8.08, 12.67, 16.54, 16.65, 15.16, 12.09, 8.06, 4.31, 2.01, 1.06)),
    "Finland": (24.6, 61.8, 4.0, 11.5, (0.8, 2.9, 7.4, 13.4, 18.1, 18.8, 17.9, 13.0, 7.5, 3.1, 1.0, 0.4)),
}
# monthly highs and lows, CHELSA V2.1 1981-2010, C, read at the places
HIGH = {"Rannoch": (2.9, 3.2, 5.2, 8.6, 12.2, 14.4, 16.0, 15.5, 12.8, 9.2, 5.8, 3.2),
        "Finland": (-4.7, -5.1, -0.3, 5.8, 13.1, 17.3, 20.2, 18.1, 12.6, 6.3, 0.6, -2.9)}
NIGHT = {"Rannoch": (-1.1, -1.4, -0.1, 1.9, 4.8, 7.6, 9.7, 9.5, 7.5, 4.8, 1.8, -0.8),
         "Finland": (-9.4, -9.9, -6.0, -1.5, 4.9, 10.2, 13.6, 12.4, 7.7, 2.8, -2.5, -7.1)}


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


if __name__ == "__main__":
    for name, (_, lat, mean, amp, sun) in PLACES.items():
        # the bench's yearly wave is coldest at New Year; the measured months are coldest at the end of January
        waves = {w: [mean - amp * cos(2 * pi * (m + o) / 12) for m in range(12)] for w, o in (("bench months", 0.5), ("coldest end of January", -0.5))}
        cases = {(w, f"range {x} C"): (t, [x] * 12) for w, t in waves.items() for x in (7.0, 9.0)}
        mids, own = [(a + b) / 2 for a, b in zip(HIGH[name], NIGHT[name])], [a - b for a, b in zip(HIGH[name], NIGHT[name])]
        cases["own months, own range", ""] = (mids, own)
        cases |= {("own months,", f"range {x} C"): (mids, [x] * 12) for x in (5.0, 9.0)}
        light = [s * d for s, d in zip(sun, DAYS)]
        print(name, "sun a day", round(sum(light) / 365.25, 2))
        for label, (t, span) in cases.items():
            left = {w.__name__: round(sum(s * rule(w(t[m], span[m], daylight(lat, m))) for m, s in enumerate(light)) / sum(light), 3) for w in (day_mtclim, day_wave)}
            over = {w.__name__: round(sum(w(t[m], span[m], daylight(lat, m)) - t[m] for m in range(12)) / 12, 1) for w in (day_mtclim, day_wave)}
            print("  ", *label, left, "day-time over the mean, C", over)
