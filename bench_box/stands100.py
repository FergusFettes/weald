"""Arran slice 3: the one-sided box at CELL m (env CELL, SKM x WKM km), shares and fronts on one-km sums; prints the lump p each stand really uses and patches per habitat. weald's copy of palimpsest-sim's kbox.py with young_lump (env LUMP), slots (env SLOTS), and per ten years: patches with every slot
taken, small slots held in them, and the year each kind first holds 1 % of each square. Every kind sown on open ground at the start, on the young ruler's middles, shared room 0.15 (weald 8bdb5c4's rule), no far seed, WITH clearing (weald's reset, one stand in INTERVAL years). Closed wood of 20 x 20 one-km squares, single trees on 900 m2 patches, K stands a habitat, own seed between squares after
50 years of seed everywhere. Whole-box share of trunk area by kind, and the share of squares holding each kind (over 1 % of
the square's trunk area), at 500, 1,000, 1,500 years. args: K seed lime|nolime ruler.csv   env SLOTS=256 (places a stand)  INTERVAL=300 SIDE=20 WEALD=folder REP=individuals|bins (ten classes, the national form: expected numbers, one mean stand a habitat, K 1)
weald's box20r.py with clearing, more dates and the time taken, by palimpsest-sim"""
import json, os, sys, time
sys.path.insert(0, os.environ["WEALD"] + "/src")
import numpy as np
from weald.bench.common import runner
from weald.core.model import RAW
from weald.ground.contract import FIELDS
from weald.ground.synthetic import SyntheticGround
from weald.taxa.library import load

import csv
INTERVAL = float(os.environ.get("INTERVAL", 300)); CELL = float(os.environ.get("CELL", 1000)); PK = round(1000 / CELL)  # cells a km
SKM, WKM = int(os.environ.get("SKM", 10)), int(os.environ.get("WKM", 10)); SIDE, WIDE = SKM * PK, WKM * PK
K, seed, lime = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3] == "lime"
RULER = {r["kind"]: float(r["middle"]) for r in csv.DictReader(open(sys.argv[4]))}
KINDS = ["hazel", "birch", "oak", "elm", "ash"]; WOOD, NEW = ("hazel", "birch", "oak"), ("elm", "ash")
print("young_m2", {k: RULER[k] for k in KINDS}, file=sys.stderr)
PER = 20.0  # seeds for one young tree, the same for every kind: the crop cancels in counted_young, and the first 50 years then sow every kind alike IN YOUNG TREES
SPLIT_FIELDS = {k.split("[")[0] for k, v in FIELDS.items() if "class" in v[2]}
g0 = SyntheticGround.sites([{"t_mean": 10.5, "t_amp": 6.5}] * SIDE, patches=WIDE, cell_m=CELL)
C0 = len(g0.classes)


class G:
    grid, classes = g0.grid, tuple(c for c in g0.classes for _ in range(K))

    def static(self):
        return g0.static()

    def accept(self, *a):
        pass

    def forcing(self, years):
        f = dict(g0.forcing(years))
        for k in list(f):
            if k.split("[")[0] in SPLIT_FIELDS and np.ndim(f[k]) >= 4 and np.shape(f[k])[3] == C0:
                f[k] = np.repeat(np.asarray(f[k]), K, axis=3) / (K if k == "site_fraction" else 1)
        yy = np.asarray(list(years))
        si = np.zeros((len(yy), SIDE, WIDE, len(KINDS)))
        for i, k in enumerate(KINDS):
            if k in WOOD:
                if not os.environ.get("OPEN"):  # the wood sown everywhere first; OPEN: none, bare ground to the east
                    si[yy < 50, :, :, i] = 1.0
            else:
                si[(yy >= 300) & (yy < 350), :, :2 * PK, i] = 1.0  # elm and ash on the two westmost columns
        f["seed_in"] = si
        return f


REP = os.environ.get("REP", "individuals")
assert REP == "individuals" or K == 1
PACKAGE = dict(height_growth="split", open_pace=True, crowd_diameter=True, split_follow=True) if os.environ.get("PACKAGE") else {}  # PACKAGE=1: the timber package
if os.environ.get("FIT"):  # the joint fit's numbers (bench_box/fitset.py)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import fitset; PACKAGE = fitset.apply()
r = runner(REP, G(), lib=load("british15").subset(KINDS), dtype="float32", seed_rain=0.0, dispersal="two_dt", support_m=3000.0, disperse_method=os.environ.get("DISP", "shift"),
           growth_budget="light", light_even=True, est_light="score", establishment="counted_young", crops=tuple((k, PER * RULER[k]) for k in KINDS), seeds_end="low", young_m2=tuple((k, RULER[k]) for k in KINDS), entry_room=0.15, **(dict(vigour_sd=0.1, patch_m2=900.0, slots=int(os.environ.get("SLOTS", 256)), young_lump=(float(os.environ["LUMP"]) if os.environ.get("LUMP") else None)) if REP == "individuals" else dict(n_bins=10, bin_move="mean")), disturbance="reset" if INTERVAL else "none", disturbance_interval=INTERVAL or None,
           mortality=("background_max_age", "slow_growth_forclim", "growth_table", "cold_dieback", "flood_stress"), **PACKAGE)
import weald
print(json.dumps(dict(rep=REP, number=r.model.cfg.number, weald=weald.__file__, disturbance=r.model.cfg.disturbance, interval=r.model.cfg.disturbance_interval, spares=r.model.cfg.reset_spares_below, room=r.model.cfg.entry_room, light=getattr(r.model.cfg, "young_light", "not in this weald"), slots=r.model.cfg.slots)), flush=True)
out, st, at, t0, took = {}, None, 0, time.time(), {}
first = np.full((SKM, WKM, len(KINDS)), -1); fullk = []
km = lambda a: a.reshape(SKM, PK, WKM, PK, *a.shape[2:]).sum((1, 3))  # sums on one-km squares
fr0 = np.asarray(r.init_state(0)["frac"]); spk = np.asarray(r.model.speaks(fr0)); lv = fr0 > 0
LUMP = r.model.cfg.young_lump
used = np.maximum(LUMP, 1 / np.where(spk > 0, spk, 1))[lv] if LUMP else None
cls = [c.name if hasattr(c, "name") else str(c) for c in G.classes][::K]
print(json.dumps(dict(cell_m=CELL, K=K, lump_p_used=None if used is None else [round(float(q), 3) for q in np.quantile(used, (0, .5, 1))],
                      patches_a_stand=[round(float(q), 2) for q in np.quantile(spk[lv], (0, .5, 1))],
                      stands_by_habitat={str(c): int(lv.reshape(lv.shape[:2] + (len(cls), K)).any(-1)[..., i].sum() * K) for i, c in enumerate(cls)},
                      patches_by_habitat={str(c): round(float(spk.reshape(spk.shape[:2] + (len(cls), K))[..., i, :].sum())) for i, c in enumerate(cls)})), flush=True)
for a in tuple(int(x) for x in os.environ.get("AT", "100,300,500,1000,1500").split(",")):
    while at < a:
        b = min(at + 10, a); st, raw, area = r.run(range(at, b), state=st, seed=seed); at = b
        n = np.asarray(st["n"]); full = (n > 0).sum(-1) >= n.shape[-1]; small = ((n > 0) & (n < 1)).sum(-1)
        land = np.asarray(st["frac"]) > 0
        fullk.append(dict(y=at, full=round(float(full[land].mean()), 3), small_in_full=round(float(small[full].mean()) if full.any() else 0.0, 1)))
        for j in range(len(raw)):
            sq = km(np.asarray(raw[j][..., RAW.index("ba")], float).sum(-2)); share = sq / np.maximum(sq.sum(-1, keepdims=True), 1e-12)
            first = np.where((first < 0) & (share > 0.01), at - len(raw) + j + 1, first)
    took[a] = round(time.time() - t0, 1)
    ba = np.asarray(raw[-1][..., RAW.index("ba")], float)  # (ny, nx, C, T)
    sq = km(ba.sum(-2))
    tot = sq.sum((0, 1))
    present = (sq / np.maximum(sq.sum(-1, keepdims=True), 1e-12) > 0.01).mean((0, 1))
    out[a] = dict(places_used=[int(v) for v in np.quantile((np.asarray(st["n"]) > 0).sum(-1), (.5, .9, 1))] if REP == "individuals" else None, ba_ha=round(1e4 * float(ba.sum()) / (SKM * WKM * 1e6), 1), share={k: round(100 * float(v / tot.sum()), 1) for k, v in zip(KINDS, tot)}, squares={k: round(100 * float(p)) for k, p in zip(KINDS, present)})
col = {k: [int(np.median(np.where(first[:, x, i] < 0, 99999, first[:, x, i]))) for x in range(WKM)] for i, k in enumerate(KINDS) if k in NEW}
fy = {k: (round(float(np.median(np.where(first[..., i] < 0, 99999, first[..., i])))), round(100 * float((first[..., i] >= 0).mean()))) for i, k in enumerate(KINDS)}
print(json.dumps(dict(rep=REP, K=K, cell_m=CELL, seed=seed, lime=lime, lump=r.model.cfg.young_lump, open=bool(os.environ.get("OPEN")), slots=int(os.environ.get("SLOTS", 256)), by_year=out, took=took, first_1pc_median_and_squares=fy, first_by_column=col, full=fullk)))
