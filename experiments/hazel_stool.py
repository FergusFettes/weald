"""Building. Hazel as a bush that sheds stems in shade and keeps itself (Config.stool_life): before and after (hazel_stool.yaml).

run as experiments/night_hazel_oak.py, with arms hazel_low, hazel_middle and hazel_high
uv run python experiments/hazel_stool.py bench FOLDER END DIR     small woods at one end (off, low, middle, high), three seeds; DIR: hungary-reserves-build
uv run python experiments/hazel_stool.py told FOLDER     the benches' table
uv run python experiments/hazel_stool.py read FOLDER     night_hazel_oak's table, then hazel's bushes"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import night_hazel_oak as night

LIVES = (None, "low", "middle", "high")
night.ARMS |= {f"hazel_{k}": ({"stool_life": k}, {}, ()) for k in LIVES[1:]}
CELLS = 24  # stands of 30 m in a bench


class Book(night.Book):
    """night_hazel_oak's, where a bush that shed stems is still the same bush; and hazel's bushes and young by themselves."""

    hazel = None

    def add(self, st):
        from weald.processes import rates

        last = self.last
        if last is not None:
            n0, tx0, d0 = last
            n, tx, wide = st["n"] > 0, st["tx"].astype(int), st["n"].shape[1]
            if n0.shape[1] < wide:
                pad = ((0, 0), (0, wide - n0.shape[1]))
                n0, tx0, d0, self.born, self.first = (np.pad(v, pad) for v in (n0, tx0, d0, self.born, self.first))
            d = np.where(n, np.asarray(rates.dbh(st["h"], self.h_max[tx])) + st["d0"], 0.0)
            same = n & n0 & (tx == self.hazel) & (tx0 == self.hazel) & (d0 >= rates.STOOL_LIFE_D - 0.05) & (d >= rates.STOOL_LIFE_D - 0.05)
            self.last = (n0, tx0, np.where(same, np.minimum(d0, d), d0))
        super().add(st)
        self.h = st["h"]

    def told(self):
        from weald.processes import rates

        n, tx, d = self.last
        on = n & (tx == self.hazel)
        bush = on & (d >= rates.STOOL_LIFE_D - 0.05)
        count = lambda v, q: float((v * self.w[:, None])[q].sum())  # noqa: E731
        return super().told() | {"bush": np.array([count(np.ones_like(d), bush), count(d, bush), count(self.h, bush), count(self.area(d), bush), count(np.ones_like(d), on & ~bush), count(self.area(d), on & ~bush)])}


def bench_wood(life, trees, bushes, years, seed, kinds=("beech", "hazel", "oak", "elm", "ash", "alder"), seeding=False):
    """trees: {kind: [(stems a ha, cm)]}; bushes: (a ha, cm). Returns bushes, hazel's crown (share of ground), its trunk and the trees' (m2/ha), and floor light, at the start and at each of `years`."""
    from weald.bench.common import make, recipe, taxa
    from weald.core.model import RAW
    from weald.ground.synthetic import SyntheticGround
    from weald.processes import rates
    from weald.run.boxes import REP, boxes

    g = SyntheticGround.sites([{"t_mean": 9.5, "precip": 800.0}] * CELLS, patches=1, cell_m=30.0)
    changes = {"disturbance": "none", "exposure_height": False, "esc_climate": False} | ({"stool_life": life} if life else {})
    cfg, _ = boxes(young_end="middle", seedling_end="lowland", drought_slopes=g.pet_form, light_even=True, bog="none", changes=changes, seed_rain=0.0)
    r = make(recipe(REP), g, lib=taxa(list(kinds)), **cfg | {"observe_light": True})
    st = r.init_state(0)
    full, ha = np.ones(st["frac"].shape), 0.09
    h_max = np.asarray(r.model.params0["h_max"])
    names, hz = list(r.lib.names), list(r.lib.names).index("hazel")
    rng = np.random.default_rng([seed, 27])
    whole = lambda x: np.floor(x * ha + rng.uniform(size=full.shape)) * full  # noqa: E731
    for k, rows in trees.items():
        for a_ha, cm in rows:
            st, _ = r.plant(st, k, whole(a_ha), float(rates.h_open(cm, h_max[names.index(k)], rates.ALLOM_S)), dbh=cm, seed=seed)
    st, _ = r.plant(st, "hazel", whole(bushes[0]), 1.3 + (min(4.0 + bushes[1] / 10, 6.0) - 1.3), dbh=bushes[1], seed=seed)
    ground = CELLS * ha

    def told(st):
        n, tx = np.asarray(st["n"]), np.asarray(st["tx"])
        d = np.asarray(rates.dbh(st["h"], h_max[tx])) + np.asarray(st["d0"])
        ba, on = n * np.pi * d**2 / 4e4, (n > 0) & (tx == hz)
        big = on & (d >= rates.STOOL_LIFE_D - 0.05)
        return [n[big].sum() / ground, (n * np.pi * d**2 / 4 / rates.HAZEL_TRUNK_CM2)[on].sum() / (ground * 1e4), ba[on].sum() / ground, ba[(n > 0) & (tx != hz)].sum() / ground, n[on & (d >= 5)].sum() / ground]

    out, at = [told(st) + [np.nan]], 0
    for y in years:
        st, raw, _ = r.run(range(at, y), state=st, seed=seed)
        at = y
        last = np.asarray(raw)[-1]
        out.append(told(st) + [float(last[..., 0, RAW.index("floor")].sum() / (CELLS * 900.0))])
    return np.array(out)


def hungary(folder):
    """The four Szalafo plots that held hazel: trees as first counted (stems a ha, cm) by weald's nearest kind, and the years between counts."""
    like = {"Quercus": "oak", "Fagus": "beech", "Carpinus": "beech", "Betula": "birch", "Populus": "birch", "Alnus": "alder", "Cerasus": "ash", "Picea": "pine", "Pinus": "pine"}
    rows = list(csv.DictReader(open(Path(folder) / "TABLE_2_TREES.csv", encoding="utf-8-sig")))
    out = {}
    for plot in sorted({r["Site_PlotID"] for r in rows if "Corylus" in r["SpeciesName"]}):
        trees = {}
        for r in rows:
            k = like.get(r["SpeciesName"].split()[0])
            if r["Site_PlotID"] == plot and k and r["AliveDead1st"] == "LIVE" and "NA" not in (r["DBH1st"], r["N_Quota1st"]):
                trees.setdefault(k, []).append((float(r["N_Quota1st"]), float(r["DBH1st"])))
        out[plot] = trees, int(next(r["YearsBetween"] for r in rows if r["Site_PlotID"] == plot))
    return out


def bench(out, end, plots, seeds=(1, 2, 3)):
    """Under trees: hazel over a third of the ground (410 bushes a ha of 14 cm), trees of 30 m2/ha closing over it, 40 and 80 years."""
    top = {"elm and ash": {"elm": [(310, 25.0)], "ash": [(310, 25.0)]}, "oak": {"oak": [(620, 25.0)]}, "beech": {"beech": [(620, 25.0)]}}
    done, life = {}, None if end == "off" else end
    for s in seeds:
        for name, trees in top.items():
            done[f"{name}|{end}|{s}"] = bench_wood(life, trees, (410, 14.0), (40, 80), s).tolist()
        done[f"alone|{end}|{s}"] = bench_wood(life, {}, (900, 8.0), (25, 50, 100, 200), s).tolist()
        for p, (trees, years) in hungary(plots).items():
            done[f"{p}|{end}|{s}"] = bench_wood(life, trees, (1000, 8.0), (years,), s, ("beech", "hazel", "oak", "ash", "birch", "pine", "alder")).tolist()
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / f"{end}.json").write_text(json.dumps(done))


def told(out, seeds=(1, 2, 3)):
    ends = [e for e in ("off", "low", "middle", "high") if (Path(out) / f"{e}.json").exists()]
    done = {k: v for e in ends for k, v in json.loads((Path(out) / f"{e}.json").read_text()).items()}
    for name in dict.fromkeys(k.split("|")[0] for k in done):
        print(f"\n{name}: bushes a ha; hazel's crown, % of ground; hazel's trunk, trees' trunk, m2/ha; hazels of 5 cm and more a ha; floor light %")
        for end in ends:
            zs = np.array([done[f"{name}|{end}|{s}"] for s in seeds])
            for j in range(zs.shape[1]):
                if j or end == ends[0]:
                    f = lambda i, m=1, q=0, z=zs[:, j]: " ".join(f"{m * v:.{q}f}" for v in z[:, i])  # noqa: E731
                    print(f"  {end:7s} step {j}: {f(0)} | {f(1, 100)} | {f(2, 1, 1)} | {f(3)} | {f(4)} | {f(5, 100, 1)}")


def read(folder):
    night.read(folder)
    print("\nhazel's bushes (6 cm and more) a ha, their mean cm and m, crown they bear, % of ground; thinner hazels a ha; mean of seeds, then crown by seed; floor light %")
    runs = {}
    for p in sorted(Path(folder).glob("*/book.npz")):
        z = np.load(p)
        a = json.loads(str(z["args"]))
        runs.setdefault((a["start"], a["arm"]), []).append(z)
    for (start, arm), zs in runs.items():
        for y in (0, 100, 300, 600, 1000, 2000):
            if all(f"bush_{y}" in z.files for z in zs):
                ha = zs[0]["under_ground_100"][0].sum() / 1e4
                b = [z[f"bush_{y}"] for z in zs]
                m = np.mean(b, 0)
                crown = [v[3] * 1e4 / 19.0 / (ha * 1e4) * 100 for v in b]
                print(f"  {start} {arm:14s} {y:5d}: {m[0] / ha:6.0f} | {m[1] / max(m[0], 1e-9):5.1f} {m[2] / max(m[0], 1e-9):4.1f} | {np.mean(crown):5.1f} | {m[4] / ha:6.0f} | " + " ".join(f"{c:.1f}" for c in crown) + (" | " + " ".join(f"{100 * float(z[f'floor_{y}']):.1f}" for z in zs) if y else ""))


def main():
    verb = sys.argv[1]
    if verb == "read":
        return read(sys.argv[2])
    if verb == "bench":
        return bench(*sys.argv[2:5])
    if verb == "told":
        return told(sys.argv[2])
    night.Book = Book
    build = night.assemble

    def named(mg, extra, a):
        nat, lib, name = build(mg, extra, a)
        Book.hazel = [str(k) for k in lib.names].index("hazel")
        return nat, lib, name

    night.assemble = named
    night.main()


if __name__ == "__main__":
    main()
