"""Building. Overnight, 1 to 2 January 2027: shade deaths, soils and trees on bog, each by one switch on today's box preset (night_shade_soil.yaml).
Every arm runs another experiment's own runner with the preset changed as ARMS says.

run from a folder whose out/ holds wold's cut of the past climate; WOLD_RAW_PATH and WOLD_OUT set
night_shade_soil.py run ARM planted|bare|arran SEED OUT         2,000 years in Dorset (soil arms 600), 300 on Arran's piece
night_shade_soil.py hand dorset|arran                            what each soil hands over, and the share of growth and entry it takes from each kind
night_shade_soil.py trees FRAME                                  the 50 km Dorset wood by soil
night_shade_soil.py read planted|bare|soil|bog DIR               one table from DIR/START-ARM-SEED
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import os

MEASURED = {"young_shade": "measured"}
POOR_FOOD, CHALK_FOOD = 1.0, 5.0  # the forest guide's poor class, and carbonate ground
ARMS = {  # changes the preset takes | over: settings it does not hold | ground: fields changed | rates: constants changed. K: a knock-out, no repair
    "preset": {},
    "p30": {"changes": {"young_p0": 0.30}},  # the high end of the assumed range
    "beech_low": {"changes": MEASURED | {"young_beech": "low"}},
    "beech_high": {"changes": MEASURED | {"young_beech": "high"}},
    "p30_low": {"changes": MEASURED | {"young_beech": "low", "young_p0": 0.30}},
    "p30_high": {"changes": MEASURED | {"young_beech": "high", "young_p0": 0.30}},
    "west_dry": {"ground": "dry"},  # K
    "west_sour": {"ground": "sour"},  # K
    "west_food": {"ground": "food", "over": {"soil_food": "measured"}},  # K: the west carbonate and the east poor ground, under the guide's rows
    "west_hungry": {"ground": "hungry", "over": {"fertility": "forclim1994"}},  # K
    "west_base": {"ground": "base", "wire": True},  # K: chalk's base status west and sand's east, with weald's own unused factor for it put on entry
    "none": {"bog": "none"},
    "growth10": {"changes": {"wet_slope_guess": 0.1}},  # the guess's low end
    "growth03": {"changes": {"wet_slope_guess": 0.03, "wet_slope_guess_fed": 0.03}},  # K
    "entry10": {"changes": {"poor_peat_entry": (("pine", 0.1), ("birch", 0.05))}},  # K: a tenth of each
    "death30": {"rates": {"WET_SURFACE_D": 0.30}},  # K: grown trees die of water from 0.3 m up, and not from 0.04
    "esc": {"over": {"very_poor": "both"}},  # the guide's yield ratio on very poor ground, 0.625 for pine and birch
    "short": {"ground": "short"},  # K: tallest trees on bog cells cut as by a tenth of the site's yield class
}
WOLD = Path(os.environ.get("WOLD_OUT", ""))
STORE, LINES = WOLD / "gb-a1ade48-coast/natural", WOLD / "rivers/britain-recorded-3f8ee24f.npz"
TEMP = Path.home() / "tmp"


def altered(out, kind):
    """A block's fields with its west half (columns 0 to 4 of ten) made extreme; "short" goes by bog and not by side."""
    out = {k: np.array(v) for k, v in out.items()}
    sf = out["site_fraction"]
    west = np.zeros(sf.shape[:-1], bool)
    west[..., :5] = True
    if kind == "dry":
        out["aet_pet_tm"] = np.where(west[..., None], 0.6 * out["aet_pet_tm"], out["aet_pet_tm"])
    elif kind == "sour":
        out["base_status"] = np.where(west[..., None], 0.1, out["base_status"])
    elif kind == "base":
        out["base_status"] = np.where(west[..., None], 1.0, 0.35) * np.ones_like(sf)
    elif kind == "food":
        out["soil_food"] = np.where(west[..., None], CHALK_FOOD, POOR_FOOD) * np.ones_like(sf)
    elif kind == "hungry":
        out["n_avail"] = np.where(west[..., None], 30.0, 100.0) * np.ones_like(sf)
    elif kind == "short":
        bog = sf[..., -1] > 0.5 * np.maximum(sf[..., 1:].sum(-1), 1e-9)
        out["gyc_share"] = np.where(bog, 0.1, 1.0) * np.broadcast_to(out["gyc_share"], bog.shape)
    else:
        raise ValueError(kind)
    return out


def switch(arm):
    """Put the arm's changes under every runner imported from here on."""
    import britain_square as bs

    import weald.run.boxes as home
    from weald.processes import rates

    a, real = ARMS[arm], home.boxes
    if bad := set(a) - {"changes", "over", "ground", "rates", "bog", "wire"}:
        raise ValueError(f"{arm}: {bad}")

    def boxes(*args, changes=None, bog=None, **kw):
        cfg, name = real(*args, changes=dict(changes or {}) | a.get("changes", {}), bog=a.get("bog", bog), **kw)
        return cfg | a.get("over", {}), name + f" arm={arm}" + (f" over={a['over']}" if "over" in a else "") + (f" ground={a['ground']}" if "ground" in a else "") + (f" rates={a['rates']}" if "rates" in a else "")

    home.boxes = boxes
    for k, v in a.get("rates", {}).items():
        assert hasattr(rates, k)
        setattr(rates, k, v)
    if a.get("wire"):
        from weald.core.model import Model

        whole = Model._rates

        def wired(self, *given, **kw):
            got = list(whole(self, *given, **kw))
            got[5] = got[5] | {"est_ok": got[5]["est_ok"] * got[5]["f_base"]}
            return tuple(got)

        Model._rates = wired
    if "ground" in a:
        plain = bs.Part.forcing

        def forcing(self, years):
            return altered(plain(self, years), a["ground"])

        bs.Part.forcing = forcing


def run(arm, start, seed, out):
    switch(arm)
    from weald.run import national

    national.SOW_STANDS = 256
    short = os.environ.get("NIGHT_YEARS")  # a try of the arm, no result
    years = short or ("600" if arm.startswith("west") else "2000")
    if start == "planted":
        import pollen_start as it

        sys.argv = ["", "run", str(STORE), str(LINES), out, str(TEMP / "pollen-start/woods"), "--seed", seed, *(["--years", short] if short else [])]
    elif start == "bare":
        import britain_square as it

        sys.argv = ["", "run", str(STORE), str(LINES), out, "--km", "10", "--block", "10", "--years", years, "--slots", "6144", "--fit", "--dtype", "float32", "--seed-years", "100", "--seed", seed,
                    "--frames", *(y for y in ("100", "300", "600", "1000", "2000") if int(y) <= int(years) or short)]
    else:
        import arran_fine_peat as it

        sys.argv = ["", "run", out, "--peat", "new", "--start", "3300", "--years", short or "300", "--seed-years", "50", "--box", "195000", "623000", "200000", "628000", "--block", "25", "--slots", "3072", "--fit", "--seed", seed, "--frames", "100", "300"]
    it.main()


def hand(place):
    """Each kind's share of best growth and its entry, by soil, before any tree stands: the model's own factors."""
    import argparse
    from types import SimpleNamespace

    import jax.numpy as jnp

    if place == "dorset":
        import britain_square as bs
        import wold
        from wold.cut import BEDROCK, SUPERFICIAL

        bs_box = (350000, 80000, 400000, 130000)
        mg, extra = square(bs_box)
        b = SimpleNamespace(km=50, block=50, period=5, slots=6144, fit=True, dtype="float32", split=1, seed_years=None, seed=1, arm="sun", sunshine=False, pool=None, far=False, state="compact", frames=[])
        nat, lib, name = bs.assemble(mg, extra, b)
        f = wold.store.fetch(bs_box, "open", STORE).fields
        soil = np.array([["unknown" if np.isnan(b_) or np.isnan(s_) else f"{BEDROCK[int(b_)]} / {SUPERFICIAL[int(s_)]}" for b_, s_ in zip(x, y)] for x, y in zip(f["bedrock_class"].astype(float), f["superficial_class"].astype(float))])
        look = [[c.name for c in mg.classes].index(k) for k in ("upper_slope", "mid_slope", "lower_slope")]
        groups = [(s, [(soil == s, c) for c in look]) for s in sorted(set(soil.ravel()), key=lambda s: -(soil == s).sum()) if (soil == s).sum() >= 40]
    else:
        import arran_fine_peat as ar

        a = argparse.Namespace(peat="new", box=(195000, 623000, 200000, 628000), start=3300, years=300, period=5, water_steps=4, seed=1, block=50, slots=6144, fit=True, pool=None, seed_years=0, state="compact", dtype="float32", bucket=128, sow=256)
        nat, mg, lib, name = ar.build(a)
        every = np.ones(mg.grid.land.shape, bool)
        groups = [("bog", [(every, len(mg.classes) - 1)]), ("not bog", [(every, c) for c in range(3, len(mg.classes) - 1)])]
    r = nat.bl[0].runner
    st = r.init_state(0, slots=64)
    fc = {k: np.asarray(v)[0] for k, v in r.forcing(range(5)).items()}
    drv = r.model._rates(st, {k: jnp.asarray(v) for k, v in fc.items()}, r.model.live(r.params))[5]
    T, names = len(lib.names), [str(t) for t in lib.names]
    fac = {k: np.asarray(v) for k, v in drv.items() if np.shape(v)[-1:] == (T,) and (k.startswith("f_") or k in ("est_ok", "flood_hazard", "h_cap"))}
    print(name, "\nfactors:", sorted(fac))
    kinds = [names.index(k) for k in ("pine", "birch", "oak", "beech", "ash", "elm", "lime", "hazel", "alder")]
    print(f"{'':44s}" + " ".join(f"{names[i]:>6}" for i in kinds))
    for what, cells in groups:
        w = [fc["site_fraction"][..., c] * m for m, c in cells]
        tot = sum(x.sum() for x in w)
        mean = lambda v: sum((x * v[..., c]).sum() for x, (_, c) in zip(w, cells)) / tot  # noqa: E731, B023
        d = fc["water_depth"][..., 4:9].mean(-1)
        print(f"{what}: {sum((x > 0).any() and (x > 0).sum() for x in w)} stands; soil {mean(fc['soil_depth']):.2f} m deep, base {mean(fc['base_status']):.2f}, water kept up {mean(fc['aet_pet_tm']):.3f}, summer water within 0.3 m {mean((d < 0.3) * 1.0):.0%}, 0.5 m {mean((d < 0.5) * 1.0):.0%}")
        for k in sorted(fac):
            v = [mean(fac[k][..., i]) for i in kinds]
            if k in ("est_ok", "flood_hazard", "h_cap") or max(v) - min(v) > 0.005 or abs(v[0] - 1) > 0.005:
                print(f"    {k:40s}" + " ".join(f"{x:6.2f}" for x in v))


def square(box):
    """Dorset's 50 km in today's climate, as britain_square runs it."""
    import wold
    from lake_district_sun import WORRELL_ZONE
    from sun_boxes import today
    from wold.exchange import Dealt
    from wold.sources import Raw

    from weald.processes import rates

    raw = Raw.default(download=False)
    first = wold.MapGround(STORE, box, rivers=LINES, evaporation="warmth")
    base = today(STORE, raw, first.squares, "sun")
    mg = wold.MapGround(STORE, box, rivers=LINES, block=5, weather=Dealt(raw, *first.squares, first.fields["dtr"], base, 10, seed=1), storms=1, water_steps=4)
    f = wold.store.fetch(box, "open", STORE).fields
    elev, aspect = np.nan_to_num(f["elevation"].astype(float)), np.nan_to_num(f["aspect"].astype(float))
    return mg, {"dams": 16.0 + (elev - 400.0) / 100.0, "gyc_share": rates.worrell_share(elev, 30.0, aspect, 0.0, WORRELL_ZONE)}


def trees(frame):
    import wold
    from wold.cut import BEDROCK, SUPERFICIAL

    z = np.load(frame)
    f = wold.store.fetch((350000, 80000, 400000, 130000), "open", STORE).fields
    b, s, ca = f["bedrock_class"].astype(float), f["superficial_class"].astype(float), z["ca"]
    names = [str(t) for t in z["taxa"]]
    top = np.argsort(-ca.sum((0, 1)))[:7]
    print(f"{'':44s}" + " ".join(f"{names[i]:>6}" for i in top))
    for i, j in sorted({(i, j) for i, j in zip(b[np.isfinite(b * s)], s[np.isfinite(b * s)])}, key=lambda q: -((b == q[0]) & (s == q[1])).sum()):
        m = (b == i) & (s == j)
        if m.sum() >= 40:
            v = ca[m].sum(0)
            print(f"{BEDROCK[int(i)] + ' / ' + SUPERFICIAL[int(j)]:36s}{m.sum():6d}  " + " ".join(f"{100 * v[q] / v.sum():6.1f}" for q in top))


def read(what, root):
    root = Path(root)
    kinds = ("pine", "birch", "hazel", "oak", "elm", "ash", "lime", "beech", "alder", "yew")
    say = lambda v, names: " ".join(f"{100 * v[names.index(k)] / max(v.sum(), 1e-9):5.1f}" for k in kinds)  # noqa: E731
    print(f"{'':34s}" + " ".join(f"{k:>5}" for k in kinds) + "   sum  kinds  (crown %, trunk %; kinds at 5 % or more of the whole crown)")
    if what == "planted":
        for p in sorted(root.glob("planted-*/book.npz")):
            z = np.load(p)
            names = [str(t) for t in z["taxa"]]
            for y in (100, 300, 600, 1000, 2000):
                if y in z["years"]:
                    c, t = z[f"ca_{y}"], z[f"size_{y}"].sum(0)
                    print(f"{p.parent.name[8:]:20s}{y:6d} crown  {say(c, names)}        {(c > 0.05 * c.sum()).sum():3d}\n{'':26s} trunk  {say(t, names)} {t.sum() / 1e4:5.1f}")
        return
    for p in sorted(root.glob({"bare": "bare-[!w]*/frame_*.npz", "soil": "bare-[pw]*/frame_*.npz", "bog": "arran-*/frame_*.npz"}[what])):
        z = np.load(p)
        names, tag = [str(t) for t in z["taxa"]], f"{p.parent.name.split('-', 1)[1]:14s}{p.stem[6:]:>6s}"
        if what == "bare":
            sides = (("", np.ones(z["ca"].shape[:2], bool)),)
        elif what == "soil":
            if "preset" not in tag and "west" not in tag or "00600" not in tag:
                continue
            west = np.zeros(z["ca"].shape[:2], bool)
            west[:, :5] = True
            sides = (("west", west), ("east", ~west))
        else:
            share = z["share"]
            bog = z["land"] & (share[..., -1] > 0.99)
            sides = (("bog", bog), ("dry", z["land"] & (share[..., -1] == 0) & (share[..., 1:].sum(-1) > 0.5)))
        for side, m in sides:
            c, t = z["ca"][m].sum(0), z["ba"][m].sum(0)
            print(f"{tag} {side:5s} crown  {say(c, names)} {c.sum() / m.sum() / (1e4 if what == 'bog' else 1e6):5.2f} {(c > 0.05 * c.sum()).sum():3d}\n{'':26s} trunk  {say(t, names)} {t.sum() / m.sum():5.1f}")


def main():
    how, *rest = sys.argv[1:]
    {"run": run, "hand": hand, "trees": trees, "read": read}[how](*rest)


if __name__ == "__main__":
    main()
