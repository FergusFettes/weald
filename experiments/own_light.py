"""Building. Each kind's growth stops at its own counted light, not at ForClim's 5 to 8 %: what wood comes (own_light.yaml)?

run as experiments/night_hazel_oak.py, with the arms below
uv run python experiments/own_light.py read FOLDER         night_hazel_oak's table, and the floor's light
uv run python experiments/own_light.py kaluga FOLDER NAME...   deaths and new stems by kind and thickness, beside Kaluga's

Arms: edge, the darkest light living trees of 6 m were counted in; half, halfway to it from today's on a log scale; hazel, hazel alone at 2.6 %.
edge_own and half_own: the same, but kinds with no count keep today's stop.
Only stems past 3 to 5 cm are touched: below that the preset already has curves of its own."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import night_hazel_oak as night

LIGHT = ("edge", "half", "hazel", "edge_own", "half_own")
night.ARMS |= {k: ({}, {}, (k,)) for k in LIGHT}
LENT = ("alder", "yew", "holly", "juniper", "rowan")  # no count: their edge is lent by shade score
BEECH = 0.017  # its darkest living leaves, closed stands near Vienna (Wiesner 1907, low-leaf-light-and-young-deaths-1.md); by shade score it would take 0.0085
TAG = 100.0
CM = (0.0, 5.0, 10.0, 20.0, 40.0, 60.0, 1e9)
# % a year, by thickness of 5-10, 10-20, 20-40, 40-60 cm (big-trees-wood.csv, 1988 to 2016-18); new past 5 cm a ha a year (kaluga-stems-1.md, 8.8 ha, 30 years)
KALUGA = {"oak": "Quercus robur", "lime": "Tilia cordata", "elm": "Ulmus glabra", "ash": "Fraxinus excelsior", "birch": "Betula", "aspen": "Populus tremula"}
NEW = {"lime": 418, "elm": 1031, "ash": 20, "oak": 0, "birch": 0, "aspen": 1}


def curve(light, kla):
    """rates.light_response_94, in numpy and without its floor."""
    g1, g9 = 1 - np.exp(-4.64 * (light - 0.05)), 2.24 * (1 - np.exp(-1.136 * (light - 0.08)))
    return g1 + (kla - 1) * (g9 - g1) / 8


def stop_today(kla):
    lo, hi = 0.05, 0.08
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if curve(mid, kla) > 0 else (mid, hi)
    return (lo + hi) / 2


def stops(names, kla, l6, arm):
    """(today's, the arm's) stopping light by kind; l6: the preset's darkest living light at 6 m, counted or lent by shade score."""
    now = np.array([stop_today(k) for k in kla])
    to = np.array([BEECH if n == "beech" else v for n, v in zip(names, l6)])
    if arm == "hazel":
        to = np.where(np.array(names) == "hazel", to, now)
    elif arm.startswith("half"):
        to = np.sqrt(now * to)
    if arm.endswith("_own"):
        to = np.where(np.isin(names, LENT), now, to)
    return now, to


def knock_out(r, names, arm):
    """Today's curve drawn along the light axis so that it is nought at the kind's own stop and unchanged in full light."""
    import jax.numpy as jnp

    from weald.processes import rates

    kla = np.array(r.params["kla94"], float)
    now, to = stops(names, kla, np.array(r.params["yl2"], float), arm)
    print(f"{arm}: " + ", ".join(f"{n} {100 * a:.1f} to {100 * b:.1f}" for n, a, b in zip(names, now, to)), flush=True)
    dtype = r.params["kla94"].dtype
    r.params["kla94"] = jnp.asarray(TAG + np.arange(len(names)), dtype)
    k_, now_, to_ = (jnp.asarray(v, dtype) for v in (kla, now, to))
    was = rates.light_response_94

    def own(light, k):
        i = jnp.clip(jnp.round(k - TAG).astype(int), 0, len(names) - 1)
        x = now_[i] + (light - to_[i]) * (1 - now_[i]) / (1 - to_[i])
        return jnp.where(k >= TAG, was(x, k_[i]), was(light, k))

    rates.light_response_94 = own


class Book(night.Book):
    """With stems standing, dead and new by thickness, each five years."""

    def clear(self):
        super().clear()
        self.tab |= dict(cm_stock=np.zeros((self.T, len(CM) - 1)), cm_dead=np.zeros((self.T, len(CM) - 1)), cm_past5=np.zeros((self.T, 1)))

    def add(self, st):
        last = self.last
        super().add(st)
        if last is None:
            return
        n, tx, d = self.last
        n0, tx0, d0 = last
        if n0.shape[1] < n.shape[1]:
            n0, tx0, d0 = (np.pad(v, ((0, 0), (0, n.shape[1] - n0.shape[1]))) for v in (n0, tx0, d0))
        stays = n & n0 & (tx == tx0) & (d >= d0 - 0.05)
        w, at = np.broadcast_to(self.w[:, None], n.shape), np.digitize(d0, CM[1:-1])
        for k, on in (("cm_stock", n0), ("cm_dead", n0 & ~stays)):
            np.add.at(self.tab[k], (tx0[on], at[on]), w[on])
        self.tab["cm_past5"][:, 0] += self.by(tx, np.ones_like(d), n & (d >= 5) & ~(stays & (d0 >= 5)))


def kaluga(folder, arms):
    import csv

    lib = Path.home() / "orchestrator/tree-lib/reports/library/big-trees-wood.csv"
    with open(lib, newline="") as f:
        told = {(q["kind"], q["cm"]): q for q in csv.DictReader(f)}
    bins = ("5-10", "10-20", "20-40", "40-60")
    print("deaths, % a year, at 5-10, 10-20, 20-40, 40-60 cm | new past 5 cm, a ha a year | stems past 5 cm, a ha\nKaluga")
    for k, latin in KALUGA.items():
        got = [next((q for (a, b), q in told.items() if a.startswith(latin) and b == c), None) for c in bins]
        print(f"  {k:6s} " + " ".join(f"{float(q['death_pct_yr']):6.2f}" if q and int(q["n"]) >= 20 else "     -" for q in got) + f" | {NEW[k] / 8.8 / 30:5.2f}")
    for arm in arms:
        z = np.load(Path(folder) / arm / "book.npz")
        names = [str(t) for t in z["taxa"]]
        for a, b in ((0, 300), (300, 600), (600, 1000)):
            ys = [y for y in range(a + 100, b + 1, 100) if f"cm_stock_{y}" in z.files]
            stock, dead, new = (sum(z[f"{q}_{y}"] for y in ys) for q in ("cm_stock", "cm_dead", "cm_past5"))
            print(f"{arm}, years {a} to {b}")
            for k in (*KALUGA, "beech", "hazel"):
                i = names.index(k)
                rate = 100 * (1 - (1 - dead[i] / np.maximum(stock[i], 1e-9)) ** 0.2)
                ha = stock[i] / (b - a) * 5 / 1e4
                print(f"  {k:6s} " + " ".join(f"{rate[j]:6.2f}" if ha[j] > 0.05 else "     -" for j in (1, 2, 3, 4)) + f" | {new[i, 0] / (b - a) / 1e4:5.2f} | " + " ".join(f"{v:6.1f}" for v in ha[1:5]))


def read(folder):
    night.read(folder)
    print("\nfloor light, %, at 100, 300, 600, 1000, 2000")
    for p in sorted(Path(folder).glob("*/book.npz")):
        z = np.load(p)
        print(f"  {p.parent.name:22s} " + " ".join(f"{100 * float(z[f'floor_{y}']):5.1f}" for y in (100, 300, 600, 1000, 2000) if f"floor_{y}" in z.files))


def main():
    if sys.argv[1] == "kaluga":
        return kaluga(sys.argv[2], sys.argv[3:])
    if sys.argv[1] == "read":
        return read(sys.argv[2])
    was = night.knock_out

    def both(r, names, which):
        was(r, names, which)
        for arm in which:
            if arm in LIGHT:
                knock_out(r, names, arm)

    night.knock_out, night.Book = both, Book
    night.main()


if __name__ == "__main__":
    main()
