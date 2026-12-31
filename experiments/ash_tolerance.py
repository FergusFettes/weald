"""Building #115. A lowland wood grown 150 years, then ash dieback for 300, with ash's tolerance passed on by seed or not (ash_tolerance.yaml).

M x M cells of a hectare with wrapped edges, one 900 m2 stand each, 14 kinds mixed. Weather and gusts are made up: 9.5 C, 750 mm, one
gust a year from a Gumbel whose 50-year gust is 36 m/s.

uv run python experiments/ash_tolerance.py count M SEED    (the wood before the disease: ash trees and seconds)
uv run python experiments/ash_tolerance.py print            (fingerprint of 60 years with the disease, to hold a changed weald against)"""
import hashlib
import sys
import time

import numpy as np

KINDS = ["pine", "birch", "rowan", "aspen", "willow", "alder", "oak", "hazel", "juniper", "holly", "ash", "elm", "beech", "lime"]
GROWN = 150
GUST_50, GUST_SCALE = 36.0, 2.7  # m/s


def ground(m, seed):
    from weald.ground.synthetic import SyntheticGround
    g = SyntheticGround.sites([dict(t_mean=9.5, t_amp=6.2, precip=750.0)] * m, patches=m, cell_m=100.0)
    low = GUST_50 + GUST_SCALE * np.log(-np.log(1 - 1 / 50))
    gusts = np.random.default_rng([115, seed]).gumbel(low, GUST_SCALE, 1000)

    def forcing(years, read=g.forcing):
        f, yy = dict(read(years)), np.asarray(list(years))
        for k, v in f.items():
            if np.ndim(v) >= 4 and np.shape(v)[3] == len(g.classes):
                f[k] = np.ascontiguousarray(np.asarray(v)[:, :, :, [1]])  # the dry class whole
        sh = np.shape(f["t_cold"])
        return f | {"site_fraction": np.ones(sh + (1,)), "gust": np.broadcast_to(gusts[yy][:, None, None, None], sh + (1,)).copy(), "gust_50": np.full(sh + (1,), GUST_50)}
    return type("G", (), {"pet_form": g.pet_form, "grid": g.grid, "classes": (g.classes[1],), "static": g.static,
                          "forcing": staticmethod(forcing), "accept": staticmethod(lambda *a: None)})()


def make(m, seed, **more):
    from weald.bench.common import runner
    from weald.run.boxes import BOXES
    from weald.taxa.library import load
    g = ground(m, seed)
    cfg = {k: v for k, v in BOXES.items() if not k.startswith(("exposure_", "esc_"))}  # flat ground: no exposure
    cfg |= dict(drought_slopes=g.pet_form, light_even=True, young_end="high", seedling_end="lowland", edges="wrapped", seed_rain=0.0, climate="fixed", wet_rule="limits")
    return runner("individuals", g, lib=load("british15").subset(KINDS), **(cfg | more))


def sow(r, m, seed):
    """Each cell starts with one kind, a tenth of its ground under crowns."""
    import jax.numpy as jnp

    from weald.processes import rates
    names, st = list(r.lib.names), r.init_state(0)
    pe = {k: np.asarray(v) for k, v in r.model.live(r.params).items()}
    cell = np.array([KINDS[i % len(KINDS)] for i in np.random.default_rng(7).permutation(m * m)])
    for k in KINDS:
        q = {a: jnp.asarray(b[names.index(k)]) for a, b in pe.items()}
        h = float(min(18.0, 0.8 * float(q["h_max"])))
        want = np.zeros(st["frac"].shape)
        want.reshape(m * m, -1)[cell == k] = 0.1 * 900.0 / float(rates.crown_area(jnp.asarray(h), q))
        st, _ = r.plant(st, k, want * (np.asarray(st["frac"]) > 0), h, seed=seed, year=0)
    return st


def ash(r, st):
    from weald.processes import rates
    h, n, q, _ = r.model._elements(st, r.model.live(r.params))
    d, n = np.asarray(rates.stem_dbh(h, q)), np.asarray(n) * (np.asarray(st["tx"]) == r.lib.names.index("ash"))
    return d, n


def count(m, seed):
    t0 = time.time()
    r = make(m, seed)
    st = r.run(range(GROWN), state=sow(r, m, seed), seed=seed)[0]
    d, n = ash(r, st)
    print(f"{m}x{m} seed {seed}: ash followed {n.sum():.0f}, under 5 cm {n[d < 5].sum():.0f}, 5 to 25 cm {n[(d >= 5) & (d <= 25)].sum():.0f}, over 25 cm {n[d > 25].sum():.0f}; "
          f"cells with ash {(n.reshape(m * m, -1).sum(-1) > 0).sum()}; {time.time() - t0:.0f} s")


def fingerprint():
    import weald
    from weald.processes.rates import DISEASES
    from weald.run.boxes import BOXES
    print(weald.__file__)
    for end in ("low", "high"):
        r = make(4, 1, disease=end, mortality=(*BOXES["mortality"], *DISEASES))
        st, raw, _ = r.run(range(60), state=sow(r, 4, 1), seed=1)
        whole = hashlib.sha256(np.asarray(raw).tobytes())
        for k in sorted(set(st) & {"n", "h", "tx", "tol", "sdl", "d0", "vig"}):
            whole.update(np.asarray(st[k]).tobytes())
        print(end, whole.hexdigest()[:16], f"ash {ash(r, st)[1].sum():.0f}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["count"]:
        count(int(sys.argv[2]), int(sys.argv[3]))
    elif sys.argv[1:2] == ["print"]:
        fingerprint()
    else:
        sys.exit(__doc__)
