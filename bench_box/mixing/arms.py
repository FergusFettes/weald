"""The mixing bench's arms (orch 25-26 Dec): two 12 km boxes, Sussex at 1 km on candidate.json and Arran's own ground at
100 m on palimpsest's arm, full settings, sun on, every kind landing evenly at one seed a m2 a year, no far founders,
7,500 to 6,000 BP, 3 seeds. Sussex: today (split 4, young_lump 0.01), a split 16, b openings every 400 years in place of
1,200 (ASSUMED), c both, d young_lump 0.1 (as Britain-2 ran). Arran: today and b only (split 1 at 100 m, where a young
lump is about one tree on the ground already, so a and d do not apply). args: out_dir (writes NAME.json each)"""
import copy, json, sys
from pathlib import Path

here = Path(__file__).parent
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
COMMON = {"years": 1500, "start": 7500, "far": False, "seed_rain": 1.0, "save_every": 1500, "state_copy": "kept"}
DROP = ("far_q", "founder", "seed_file", "checkpoint", "every")
boxes = {
    "sussex": (json.loads((here.parent / "arms/candidate.json").read_text()), [520000, 120000, 532000, 132000], [12, 12], 4),
    "arran": (json.loads((here / "arran-100m.json").read_text()), [190000, 630000, 202000, 642000], [120, 120], 1),
}
arms = {"sussex": {"today": {}, "a16": {"split": 16}, "b400": {"model": {"reset_besides_wind": 400}},
                   "c16-400": {"split": 16, "model": {"reset_besides_wind": 400}}, "d-lump0.1": {"model": {"young_lump": 0.1}}},
        "arran": {"today": {}, "b400": {"model": {"reset_besides_wind": 400}}}}
for box, (base, bounds, block, split) in boxes.items():
    for name, change in arms[box].items():
        for seed in (1, 2, 3):
            a = copy.deepcopy(base)
            for k in DROP:
                a.pop(k, None)
            a |= COMMON | {"bounds": bounds, "block": block, "split": split, "seed": seed}
            a["model"] = a["model"] | change.get("model", {})
            a |= {k: v for k, v in change.items() if k != "model"}
            if box == "sussex":  # building ground only: the national peat file, worked or not on these squares
                a |= {"every": 1, "run": "peat-nation-68f4a91-before/nation-washes-3.0-lakes.npz", "run_covers": "part"}
            label = f"mix-{box}-{name}-{seed}"
            a["label"], a["mix"] = label, f"/work/weald/bench_box/{label}/mix.npz"
            (out / f"{label}.json").write_text(json.dumps(a))
print(len(list(out.glob("*.json"))))
