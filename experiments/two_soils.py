"""Building. Do chalk and clay part? wold's store of water by soil texture, and counted soil curves on entry of ash, hazel and elm (two_soils.yaml).

WOLD_RAW_PATH and WOLD_OUT set; wold at 082a132 or later
two_soils.py hand               what chalk and clay hand over, and the share of growth and entry each kind keeps there
two_soils.py run ARM SEED OUT   the middle 10 km of Dorset from bare ground, 2,000 years
two_soils.py read FOLDER        crown and trunk on chalk and on clay, from FOLDER/ARM_SEED"""

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import night_shade_soil as night

ARMS = {"base": (None, None), "water": ("moderate", None), "curves": (None, "hard"), "both": ("moderate", "hard"), "curves_mild": (None, "mild")}  # wold's store, curves
# Share of a kind's best chance, by pH. wold hands a rank of 0 to 1 and no pH: pH = 3.5 + 4.5 x rank is assumed (chalk 7.8, clay 6.2)
PH = (3.5, 4.5)
HAZEL = (3.5, 4, 4.5, 5, 5.5, 6, 6.8, 8), (0.16, 0.30, 0.46, 0.64, 0.80, 0.92, 1, 0.84)  # Coudun 2005, 3,810 plots (hazel-two-counts-1.md)
ELM = (4.7, 6.0, 7.1, 8.0), (0.0, 0.1, 1.0, 1.0)  # wych elm: none below 4.7, rare below 6, best 7.1 to 8 (soil-ph-trees-1.md); "rare" taken as a tenth
ASH_BASE = (0.10, 0.20, 0.50, 0.90), (0.0, 0.007, 0.087, 1.0)  # Vosges counts by base saturation (grown-poor-ground-1.md), wold's rank read as that share
ASH_PH = (4.2, 5.0), (0.0, 1.0)  # mild: absent below 4.2, good stands from 5 (soil-ph-trees-1.md)
KINDS = ("pine", "birch", "hazel", "oak", "elm", "ash", "lime", "beech", "alder", "yew")
YEARS = (100, 300, 600, 1000, 2000)


def entry(base, how, interp=np.interp):
    """{kind: share of its entry kept} on ground of these base ranks."""
    ph = PH[0] + PH[1] * base
    ash = interp(ph, *map(np.array, ASH_PH)) if how == "mild" else interp(base, *map(np.array, ASH_BASE))
    return {"ash": ash, "hazel": interp(ph, *map(np.array, HAZEL)), "elm": interp(ph, *map(np.array, ELM))}


def switch(arm):
    import jax.numpy as jnp
    import wold

    from weald.bench.common import taxa
    from weald.core.model import Model

    store, curves = ARMS[arm]
    if store:
        plain = wold.MapGround
        wold.MapGround = lambda *a, **k: plain(*a, **k | {"awc_structure": store})
    if curves:
        names, whole = [str(t) for t in taxa().names], Model._rates

        def wired(self, state, f, *rest, **kw):
            got = list(whole(self, state, f, *rest, **kw))
            ok = got[5]["est_ok"]
            keep = jnp.ones_like(ok)
            for kind, v in entry(f["base_status"], curves, jnp.interp).items():
                keep = keep.at[..., names.index(kind)].set(v)
            got[5] = got[5] | {"est_ok": ok * keep}
            return tuple(got)

        Model._rates = wired


def run(arm, seed, out):
    import britain_square as bs

    switch(arm)
    short = os.environ.get("NIGHT_YEARS")
    sys.argv = ["", "run", str(night.STORE), str(night.LINES), out, "--km", "10", "--block", "10", "--years", short or "2000", "--slots", "6144", "--fit", "--dtype", "float32", "--seed-years", "100", "--seed", seed,
                "--frames", *([short] if short else map(str, YEARS))]
    bs.main()


def soils():
    import britain_square as bs
    import wold
    from wold.cut import BEDROCK, SUPERFICIAL

    x, y = bs.MIDDLE
    f = wold.store.fetch((x - 5000, y - 5000, x + 5000, y + 5000), "open", night.STORE).fields
    b, s = np.nan_to_num(f["bedrock_class"]).astype(int), np.nan_to_num(f["superficial_class"]).astype(int)
    bare = s == list(SUPERFICIAL).index("none_mapped")
    return {k: bare & (b == list(BEDROCK).index(k2)) for k, k2 in (("chalk", "chalk"), ("clay", "mudstone_shale"))}


def hand():
    import argparse

    import britain_square as bs
    import jax.numpy as jnp
    import wold

    where, plain = soils(), wold.MapGround
    for arm in ("base", "water"):
        wold.MapGround = plain
        switch(arm)
        a = argparse.Namespace(store=night.STORE, lines=night.LINES, km=10, middle=bs.MIDDLE, block=10, period=5, years=20, slots=6144, fit=True, dtype="float32", split=1, seed_years=100, seed=1, arm="sun", sunshine=False, pool=None, far=False, state="compact", frames=[], water_steps=4)
        mg, extra = bs.ground(a)
        nat, lib, _ = bs.assemble(mg, extra, a)
        r, names = nat.bl[0].runner, [str(t) for t in lib.names]
        fc = {k: np.asarray(v).mean(0) for k, v in r.forcing(range(5)).items()}
        drv = r.model._rates(r.init_state(0, slots=64), {k: jnp.asarray(v) for k, v in fc.items()}, r.model.live(r.params))[5]
        w = fc["site_fraction"] * ~np.array([c.treeless for c in mg.classes])
        held = mg.static()["awc"]
        print(f"{arm:30s}" + " ".join(f"{k:>6}" for k in KINDS))
        for soil, m in where.items():
            g = w * m[..., None]
            mean = lambda v, g=g: float((g * v).sum() / g.sum())  # noqa: E731
            print(f"  {soil}: {m.sum()} squares, soil {mean(fc['soil_depth']):.2f} m, holds {held[m].mean():.0f} mm, base {mean(fc['base_status']):.2f}, water kept up {mean(fc['aet_pet_tm']):.3f}, nitrogen {mean(fc['n_avail']) if 'n_avail' in fc else np.nan:.0f}")
            for k, v in drv.items():
                v = np.asarray(v)
                if v.shape[-1:] == (len(names),) and (k.startswith("f_") or k == "est_ok"):
                    q = [mean(np.broadcast_to(v, (*g.shape, len(names)))[..., names.index(i)]) for i in KINDS]
                    if min(q) < 0.995:
                        print(f"    {k:26s}" + " ".join(f"{x:6.2f}" for x in q))
    for how in ("hard", "mild"):
        print(f"entry kept, {how}: " + "; ".join(f"{s} " + ", ".join(f"{k} {float(v):.2f}" for k, v in entry(np.float64(b), how).items()) for s, b in (("chalk", 0.96), ("clay", 0.61))))


def read(folder):
    where = soils()
    runs = sorted(Path(folder).glob("*_[123]"))
    arms = [a for a in ARMS if any(r.name.rsplit("_", 1)[0] == a for r in runs)]
    for word, key in (("crown", "ca"), ("trunk", "ba")):
        for y in YEARS:
            print(f"\n{word}, % at {y}, each seed\n{'':20s}" + "".join(f"{k:>16s}" for k in KINDS) + f"{'whole':>20s}")
            for arm in arms:
                fs = [p / f"frame_{y:05d}.npz" for p in runs if p.name.rsplit("_", 1)[0] == arm]
                zs = [np.load(p) for p in fs if p.exists()]
                for soil, m in where.items():
                    got = [(z[key][m].sum(0), [str(t) for t in z["taxa"]]) for z in zs]
                    if got:
                        print(f"{arm + ' ' + soil:20s}" + "".join(f"{' '.join(f'{100 * v[n.index(k)] / v.sum():.1f}' for v, n in got):>16s}" for k in KINDS) + f"{' '.join(f'{v.sum() / m.sum():.3g}' for v, _ in got):>20s}")


if __name__ == "__main__":
    {"run": run, "hand": hand, "read": read}[sys.argv[1]](*sys.argv[2:])
