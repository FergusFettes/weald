"""A first look at what weald grows: one stand as a card of four panels, or a box of real ground as maps.

uv run --with matplotlib python scripts/picture.py OUT.png --site rannoch                                       one stand; nothing to download
uv run --with matplotlib --extra tiles python scripts/picture.py OUT.png --store STORE --bbox XMIN YMIN XMAX YMAX   a box of a wold store

Trees grow by the 'boxes' rules (weald.run.boxes). Neither made-up ground nor a store says how windy or open a place is, so gusts, windiness and the
share of full height are guesses, below; so is the climate of each named site. Deer eat by weald's own rule (processes/browse.py, middle), with half the
country open grass, also a guess. A picture is a look at the model, not a forecast for the place."""

import argparse
import csv
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch

from weald.bench.common import make, recipe, taxa
from weald.ground.synthetic import SyntheticGround
from weald.processes import browse, rates
from weald.run.boxes import BOXES, REP, boxes
from weald.run.runner import per_ha

STEP = 5  # years between looks; deer meet the trees as often
PATCH = BOXES["patch_m2"]
PLANTED = 2500.0  # stems a ha, at 1.3 m
TALL = (np.array(rates.SEEDLING_EDGES[:-1]) + np.array(rates.SEEDLING_EDGES[1:])) / 2  # m, the middle of each height class of seedlings
GRASS = 0.5  # share of the country round that is open grass; a guess
# dams: windiness score; share: of full height that the exposure allows; gust: the 50-year gust, m/s. All guesses
WIND = {"dams": 14.0, "share": 0.9, "gust": 40.0}
SITES = {
    "rannoch": ({"t_mean": 7.0, "t_amp": 5.8, "precip": 1800.0}, {"dams": 16.0, "share": 0.8, "gust": 42.0}, ["pine", "birch"]),
    "mar-lodge": ({"t_mean": 6.0, "t_amp": 6.5, "precip": 1000.0}, {"dams": 16.0, "share": 0.8, "gust": 42.0}, ["pine", "birch"]),
    "lowland-oak": ({"t_mean": 10.0, "t_amp": 6.5, "precip": 700.0}, {"dams": 11.0, "share": 1.0, "gust": 36.0}, ["oak", "birch", "beech"]),
}
CROP = {"oak": 13, "hazel": 7, "pine": 77, "birch": 3800, "beech": 145, "ash": 430, "lime": 300, "elm": 2325}  # seed a m2 a year from outside, as bench_box has it
TABLE = {"pine": "SP", "oak": "Oak", "beech": "Beech", "birch": "SAB", "ash": "SAB"}  # Booklet 34's name for a kind
BOOKLET = Path(__file__).parents[1] / "checks/data/bk34_main_crop.csv"
COLOUR = {"pine": "#257de0", "birch": "#f47230", "oak": "#00b894", "beech": "#6a4ce2", "ash": "#ee7fac", "hazel": "#008a17", "lime": "#f2a600", "elm": "#ec4647"}  # a kind keeps its colour in every picture
INK, MUTED, RULE = "#191919", "#666666", "#e7e7e7"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#257de0", "#0e3d7e"])


class Ground:
    """Any weald ground, with what 'boxes' asks for besides: wind, seed from outside, and the year's bites."""

    def __init__(self, g, kinds, wind, seed, keep=None):
        self.g, self.kinds, self.wind, self.seed, self.keep = g, kinds, wind, seed, keep
        self.grid, self.static, self.accept, self.pet_form = g.grid, g.static, g.accept, getattr(g, "pet_form", "runs")  # runs: wold's own evaporation, which its MapGround does not name
        self.classes = tuple(g.classes if keep is None else [g.classes[i] for i in keep])
        self.first = None
        self.bitten = None  # (rows, columns, classes, kinds)

    def forcing(self, years):
        f, C = dict(self.g.forcing(years)), len(self.classes)
        self.first = self.first or f  # kept, for a coupled ground cannot be asked again
        if self.keep is not None:  # one kind of ground, taking the whole cell
            f = {k: np.asarray(v)[:, :, :, self.keep] if np.ndim(v) >= 4 and np.shape(v)[3] == len(self.g.classes) else v for k, v in f.items()}
            f["site_fraction"] = np.ones(np.shape(f["t_cold"]) + (C,))
        cells = np.shape(f["t_cold"])
        if "gust" not in f:  # a year's worst gust: Gumbel, its spread a tenth of the 50-year gust or a little less
            spread = self.wind["gust"] / 10.9
            worst = [self.wind["gust"] - 3.9 * spread + np.random.default_rng([self.seed, 34, y]).gumbel(0.0, spread) for y in years]
            f |= {"gust": np.broadcast_to(np.array(worst)[:, None, None, None], cells + (C,)).copy(), "gust_50": np.full(cells + (C,), self.wind["gust"])}
        f |= {"dams": np.full(cells, self.wind["dams"]), "gyc_share": np.full(cells, self.wind["share"]),
              "seed_in": np.broadcast_to([float(CROP[k]) for k in self.kinds], cells + (len(self.kinds),)).copy()}
        if self.bitten is not None:
            b = np.broadcast_to(self.bitten, (len(years),) + self.bitten.shape)
            small = np.repeat(b[..., None], len(rates.SEEDLING_EDGES) - 1, -1)
            f |= {"browse_lost": b.copy(), "browsed": browse.KILL * b, "seedling_bitten": small, "seedling_killed": browse.KILL * small}
        return f


def bites(deer, look):
    """Share bitten of each kind within reach, by weald's browsing rule on what stands there now."""
    share = look["area"] / np.maximum(look["area"].sum(-1, keepdims=True), 1e-9)
    offer = browse.offer(look["stems"], look["dbh"], look["h"], look["halves"])  # kg a ha of each stand, by kind
    of_cell = (offer * share[..., None]).sum(2)
    crowns = (look["cover"].sum(-1).clip(0, 1) * share).sum(-1)
    eaten = browse.taken(deer, of_cell.sum(-1), crowns, 0.0, GRASS, GRASS)
    b = browse.split(eaten, of_cell, [browse.SCOTTISH[k] for k in look["kinds"]])
    return np.broadcast_to(b[:, :, None], offer.shape)


def read(run, state, raw, area, year):
    """What stands: a ha of each stand (rows, columns, classes), by kind and, for stems, by tree slot."""
    h, n, q, _ = run.model._elements(state, run.model.live(run.params))
    h, n, d = np.asarray(h), np.asarray(n) / PATCH * 1e4, np.asarray(rates.stem_dbh(h, q))
    kind = np.asarray(state["tx"])[..., None, :] == np.arange(len(run.lib.names))[:, None]
    stand, young = per_ha(raw[-1], area[-1]), np.asarray(state["sdl"]) / PATCH * 1e4
    return {"year": year, "kinds": run.lib.names, "area": area[-1], "ba": stand[..., 1], "cover": stand[..., 4], "h": h[..., None, :], "dbh": d[..., None, :],
            "stems": n[..., None, :] * kind, "young": young.sum(-1),
            "halves": (young * TALL).sum(-1) / 0.5}  # as seedlings of half a metre, for which the browsing rule was written


def grow(ground, kinds, years, end, seed, deer, start):
    """A look every STEP years."""
    cfg, name = boxes(young_end=end, seedling_end="hill", bog="none", drought_slopes=ground.pet_form, edges="wrapped", light_even=True, seed_rain=0.0, observe="stand",
                      changes={"leaf_crown": tuple(r for r in BOXES["leaf_crown"] if r[0] in kinds), "drought_keep": tuple(k for k in BOXES["drought_keep"] if k in kinds)})
    print(name, file=sys.stderr)
    run = make(recipe(REP), ground, lib=taxa(kinds), chunk=STEP, **cfg)
    state, looks = run.init_state(0), []
    if start == "planted":  # the kind named first; the rest come by seed
        state, _ = run.plant(state, kinds[0], (np.asarray(state["frac"]) > 0) * round(PLANTED * PATCH / 1e4), 1.3, seed=seed, year=0)
    for y in range(0, years, STEP):
        state, raw, area = run.run(range(y, min(y + STEP, years)), state=state, seed=seed)
        looks.append(read(run, state, raw, area, min(y + STEP, years)))
        ground.bitten = bites(deer, looks[-1]) if deer else None
    return looks


def mean(look, x):
    """Over all land where trees may stand, by its area: x is (rows, columns, classes, ...)."""
    w = look["area"].reshape(look["area"].shape + (1,) * (np.ndim(x) - 3))
    return (x * w).sum((0, 1, 2)) / look["area"].sum()


def top_height(look, a_ha=100):
    """Mean height of the 100 thickest trees a ha, over stands."""
    n, h, d = look["stems"].sum(-2), look["h"][..., 0, :], look["dbh"][..., 0, :]
    order = np.argsort(np.where(n > 0, -d, np.inf), -1)
    n, h = np.take_along_axis(n, order, -1), np.take_along_axis(h, order, -1)
    n = np.clip(a_ha - (np.cumsum(n, -1) - n), 0, n)
    return float((n * h).sum() / max(n.sum(), 1e-9))


def plain(ax, title, **kw):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set(**kw)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c2c2c2")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=RULE, lw=0.8)
    ax.set_axisbelow(True)


def booklet(ax, kind, years):
    """Booklet 34's top height by age, a line for each yield class, if the table is here."""
    if not (BOOKLET.exists() and kind in TABLE):
        return
    with open(BOOKLET) as f:
        rows = [r for r in csv.DictReader(f) if r["species"] == TABLE[kind] and int(r["age"]) <= years]
    for yc in sorted({int(r["yield_class"]) for r in rows}):
        x, y = zip(*sorted((int(r["age"]), float(r["top_height_m"])) for r in rows if int(r["yield_class"]) == yc), strict=True)
        ax.plot(x, y, color="#b9b8b0", lw=1.2, zorder=1, label="Booklet 34, by yield class" if yc == min(int(r["yield_class"]) for r in rows) else None)
        ax.annotate(f"{yc}", (x[-1], y[-1]), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=MUTED)


def stand(a):
    climate, wind, kinds = SITES[a.site]
    kinds = a.species or kinds
    runs = {}
    for end in ("low", "high"):
        g = SyntheticGround.sites([climate] * a.cells, patches=a.cells, cell_m=100.0)
        runs[end] = grow(Ground(g, kinds, wind, a.seed, keep=[1]), kinds, a.years, end, a.seed, a.deer, a.start)
    age = [k["year"] for k in runs["low"]]
    most = kinds[0] if a.start == "planted" else kinds[int(np.argmax(mean(runs["low"][-1], runs["low"][-1]["ba"])))]

    def band(ax, of, colour, label):
        lo, hi = (np.array([of(k) for k in runs[e]]) for e in ("low", "high"))
        ax.fill_between(age, np.minimum(lo, hi), np.maximum(lo, hi), color=colour, alpha=0.25, lw=0)
        ax.plot(age, (lo + hi) / 2, color=colour, lw=2, label=label)

    fig = plt.figure(figsize=(12, 8.6), layout="constrained")
    grid = fig.add_gridspec(2, 2)
    top, ba, size = (fig.add_subplot(grid[i]) for i in ((0, 0), (0, 1), (1, 0)))
    below = grid[1, 1].subgridspec(2, 1)
    young, cover = (fig.add_subplot(below[i]) for i in (0, 1))
    booklet(top, most, a.years)
    band(top, top_height, INK, "weald, all kinds")
    plain(top, f"Top height, beside {most} in the yield tables" if most in TABLE and BOOKLET.exists() else "Top height", xlabel="years", ylabel="m", ylim=(0, None))
    for i, k in enumerate(kinds):
        band(ba, lambda look, i=i: mean(look, look["ba"])[i], COLOUR[k], k)
    plain(ba, "Trunk area by kind", xlabel="years", ylabel="m² a ha", ylim=(0, None))
    edges, bars = np.arange(0, 85, 5), np.zeros((len(kinds), 16))
    for look in (runs["low"][-1], runs["high"][-1]):  # the mean of the two ends
        d = np.broadcast_to(look["dbh"], look["stems"].shape)
        for i in range(len(kinds)):
            w = look["stems"][..., i, :] * (look["area"] / look["area"].sum())[..., None]
            bars[i] += np.histogram(np.clip(d[..., i, :], 0, 79.9), edges, weights=w)[0] / 2
    for i, k in enumerate(kinds):
        size.bar(edges[:-1] + 2.5, bars[i], 4.4, bottom=bars[:i].sum(0), color=COLOUR[k], edgecolor="white", lw=1, label=k)
    plain(size, f"Trunk thickness at {a.years} years", xlabel="cm at breast height, 5 cm classes", ylabel="stems a ha", ylim=(0, max(1.05 * bars.sum(0).max(), 1.0)))
    band(young, lambda k: mean(k, k["young"]).sum(), "#257de0", "")
    plain(young, "Young trees under 1.3 m", ylabel="a ha", ylim=(0, None))
    band(cover, lambda k: 100 * mean(k, k["cover"].sum(-1).clip(0, 1)[..., None])[0], "#257de0", "")
    plain(cover, "Ground under crowns", xlabel="years", ylabel="%", ylim=(0, 100))
    for ax in (top, ba, size):
        ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.suptitle(f"{a.site}, from {a.start} ground, {a.deer:g} deer a km²" if a.start == "bare" else f"{a.site}, planted with {kinds[0]}, {a.deer:g} deer a km²", x=0.01, ha="left", fontsize=14)
    fig.supxlabel(f"Bands run between weald's low and high ends for young trees' growth in shade; one seed ({a.seed}), {a.cells**2} stands. Climate and wind are guesses for the place.", fontsize=9, color=MUTED)
    return fig


def real_ground(a):
    """A box of a store: by weald's own reader, or by wold's MapGround where the store is on the web or --coupled asks for water that answers to the trees."""
    if a.coupled or "://" in a.store:
        try:
            import wold
        except ImportError:
            sys.exit("a store on the web, or --coupled, needs wold beside weald: add --with-editable PATH_TO_WOLD to uv run")
        return wold.MapGround(a.store, a.bbox, block=STEP, storms=a.seed)
    from weald.ground.tiles import TileGround
    g = TileGround(a.store, tuple(a.bbox), wetness="cell", fallbacks={"base_status": 0.5, "base_status[class]": 0.5})
    if g.used["fallbacks"]:
        print(f"not in the store, set to a middling value: {', '.join(g.used['fallbacks'])}", file=sys.stderr)
    return g


def area(a):
    kinds = a.species or ["pine", "birch", "oak"]
    g = real_ground(a)
    ground = Ground(g, kinds, WIND, a.seed)
    looks = grow(ground, kinds, a.years, a.end, a.seed, a.deer, a.start)
    first = ground.first
    names = [c.name.replace("_", " ") for c in g.classes]
    dry_land = np.array([not c.treeless for c in g.classes])
    west, south, east, north = (v / 1000 for v in a.bbox)
    here = {"extent": (west, east, south, north), "interpolation": "nearest"}
    share = np.asarray(first["site_fraction"])[0]
    land = (share * dry_land).sum(-1)
    wet = np.asarray(first["wetness"])[0] if "wetness" in first else np.broadcast_to([c.wetness for c in g.classes], share.shape)

    def cell(look, x):  # over each cell's land; sea and lakes stay blank
        w = look["area"] * dry_land
        return np.where(land > 0, (x * w).sum(-1) / np.maximum(w.sum(-1), 1e-9), np.nan)

    shown = [looks[i] for i in sorted({len(looks) // 4, len(looks) // 2, len(looks) - 1})]
    fig, axes = plt.subplots(len(shown) + 1, 4, figsize=(16, 3.7 * (len(shown) + 1)), layout="constrained", squeeze=False)

    def show(ax, x, title, label, **kw):
        fig.colorbar(ax.imshow(x, **({"cmap": BLUES} | kw), **here), ax=ax, label=label)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.tick_params(colors=MUTED, labelsize=8)

    most_ba = max(np.nanmax(cell(k, k["ba"].sum(-1))) for k in shown)
    most_young = max(np.nanmax(cell(k, k["young"].sum(-1))) for k in shown)
    for row, look in zip(axes, shown, strict=False):
        by_kind = np.stack([cell(look, look["ba"][..., i]) for i in range(len(kinds))], -1)
        lead = np.where((land > 0) & (np.nan_to_num(by_kind).sum(-1) > 0), np.nan_to_num(by_kind).argmax(-1), np.nan)
        row[0].imshow(lead, cmap=ListedColormap([COLOUR[k] for k in kinds]), vmin=-0.5, vmax=len(kinds) - 0.5, **here)
        row[0].legend(handles=[Patch(color=COLOUR[k], label=k) for k in kinds], loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=9)
        row[0].set_title(f"{look['year']} years: leading kind", loc="left", fontsize=11, color=INK)
        row[0].tick_params(colors=MUTED, labelsize=8)
        show(row[1], 100 * cell(look, look["cover"].sum(-1).clip(0, 1)), "Ground under crowns", "%", vmin=0, vmax=100)
        show(row[2], cell(look, look["ba"].sum(-1)), "Trunk area", "m² a ha", vmin=0, vmax=max(most_ba, 1e-9))
        show(row[3], cell(look, look["young"].sum(-1)), "Young trees under 1.3 m", "a ha", vmin=0, vmax=max(most_young, 1e-9))
    height, water, over, habitat = axes[-1]
    show(height, np.where(land > 0, np.asarray(g.static()["elevation"]), np.nan), "Height of the land", "m")
    show(water, np.where(land > 0, (wet * share * dry_land).sum(-1) / np.maximum(land, 1e-9), np.nan), "Wetness of the ground", "0 dry to 1 wet", vmin=0, vmax=1)
    for i, k in enumerate(kinds):
        over.plot([x["year"] for x in looks], [np.nansum(cell(x, x["ba"][..., i]) * land) / land.sum() for x in looks], color=COLOUR[k], lw=2, label=k)
    plain(over, "Trunk area over the box", xlabel="years", ylabel="m² a ha of land", ylim=(0, None))
    over.legend(frameon=False, fontsize=9)
    last, there = looks[-1], [c for c in range(len(names)) if dry_land[c] and looks[-1]["area"][..., c].sum() > 0]
    left = np.zeros(len(there))
    for i, k in enumerate(kinds):
        x = np.array([(last["ba"][..., c, i] * last["area"][..., c]).sum() / last["area"][..., c].sum() for c in there])
        habitat.barh([names[c] for c in there], x, 0.6, left=left, color=COLOUR[k], edgecolor="white", lw=1)
        left += x
    plain(habitat, f"By habitat at {last['year']} years", xlabel="m² a ha")
    habitat.grid(False)
    fig.suptitle(f"From {a.start} ground, {a.deer:g} deer a km², young trees at weald's {a.end} end", x=0.01, ha="left", fontsize=14)
    fig.supxlabel("Kilometres on the store's own grid. One seed. How windy and open the ground is, is a guess, the same everywhere.", fontsize=9, color=MUTED)
    return fig


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--site", choices=SITES, default="rannoch")
    ap.add_argument("--store", help="a wold store: a folder, or an address if wold is installed; maps instead of one stand")
    ap.add_argument("--bbox", type=float, nargs=4, metavar=("XMIN", "YMIN", "XMAX", "YMAX"), help="metres, on the store's grid")
    ap.add_argument("--coupled", action="store_true", help="read the store through wold, whose water answers to the trees")
    ap.add_argument("--years", type=int, default=100)
    ap.add_argument("--deer", type=float, default=0.0, help="a km2")
    ap.add_argument("--species", nargs="+", choices=CROP, help="the first is the one planted")
    ap.add_argument("--start", choices=("bare", "planted"), default="bare")
    ap.add_argument("--end", choices=("low", "high"), default="low", help="maps: how well young trees grow in shade; a stand shows both")
    ap.add_argument("--cells", type=int, default=3, help="a stand is this many squared, averaged")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    if bool(a.store) != bool(a.bbox):
        ap.error("--store and --bbox go together")
    if a.years < 1 or a.cells < 1 or a.deer < 0:
        ap.error("--years and --cells from 1, --deer from 0")
    fig = area(a) if a.store else stand(a)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=110, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
