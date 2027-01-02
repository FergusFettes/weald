"""Building. Which of its two death rules loses oak, and what stops oaks of 4 to 20 cm (oak_stops.yaml)?

run as experiments/night_hazel_oak.py, with the arms below; --stops counts what holds stopped trees, and changes nothing
uv run python experiments/oak_stops.py stops FOLDER     the table of causes, every run in it whose name starts with stops
uv run python experiments/oak_stops.py read FOLDER      night_hazel_oak's table

Arms, all knock-outs on oak alone: ko_oak_shade, no death by the shade rule of the young (shade_young) under 20 cm; ko_oak_stopped, no death of
stopped trees (slow_growth_forclim) under 20 cm; ko_oak_light5, oak's growth stops at 5 % light, as beech's, and not at 8."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import night_hazel_oak as night

night.ARMS |= {k: ({}, {}, (k[3:],)) for k in ("ko_oak_shade", "ko_oak_stopped", "ko_oak_light5")}
RULE = {"oak_shade": "shade_young", "oak_stopped": "slow_growth_forclim"}
OAK_TAG = 9.5  # a light class of its own, so that oak's curve can be told from birch's and pine's, also 9
SIZES = (4.0, 7.0, 12.0, 20.0)
LIGHTS = (0, 0.05, 0.065, 0.084, 0.12, 0.2, 1.01)  # 0.084: where the class 9 curve's root passes a tenth
CAUSES = ("growing", "light alone", "drought alone", "wood alone", "any one of several", "light and wood together", "light and drought together", "none of these")
SHOW = ("oak", "elm", "ash", "beech", "lime", "hazel")
GROW = "optimum_times_reduction"


def curve_at(light, kla, dark):
    """light_response_94 with the intolerant curve's stop, 0.08, moved to `dark`."""
    import jax.numpy as jnp

    g1 = 1 - jnp.exp(-4.64 * (light - 0.05))
    g9 = 2.24 * (1 - jnp.exp(-1.136 * (light - dark)))
    return jnp.maximum(g1 + (kla - 1) * (g9 - g1) / 8, 0.0)


def knock_out(r, names, which):
    import jax.numpy as jnp

    from weald.processes import rates

    oak = np.arange(len(names)) == names.index("oak")
    for key, rule in RULE.items():
        if key in which:
            tag = f"ko_{key}"
            r.params[tag] = jnp.asarray(oak, r.params["young_m2"].dtype)
            i = r.cfg.mortality.index(rule)
            m = r.model.mort[i]
            r.model.mort[i] = lambda R, drv, p, m=m, tag=tag: jnp.where((p[tag] > 0) & (drv["dbh"] < night.YOUNG_D), 0.0, m(R, drv, p))
    if "oak_light5" in which:
        was = rates.light_response_94
        kla = np.array(r.params["kla94"])
        assert kla[oak] == 9.0
        kla[oak] = OAK_TAG
        r.params["kla94"] = jnp.asarray(kla)
        rates.light_response_94 = lambda light, k: jnp.where(k > 9.2, curve_at(light, 9.0, 0.05), was(light, jnp.minimum(k, 9.0)))


SUM = {}


def watch(r, names):
    """Each year, for every stopped tree of 4 to 20 cm, give back one cut with all else as it was, and count what would set it growing."""
    import jax
    import jax.numpy as jnp

    from weald.processes import rates
    from weald.processes.registry import get

    c, T = r.cfg, len(names)
    assert (c.combine, c.allometry, c.kg_rule, c.kla_source, c.light_curve, c.height_growth, c.growth_budget) == ("square_root", "light", "g1", "shade_tol", "forclim1994", "kg", "light")
    r.params["kind_id"] = jnp.arange(T, dtype=r.params["young_m2"].dtype)
    budget, grow, seen = rates.light_budget, get("growth", GROW).fn, {}

    def watched(h, n, g, L, p, frac_ndim, floor, area, rsds, dd=None, leaf=None):
        seen["at"] = (h, n, L, frac_ndim, floor, area, rsds, dd, leaf)
        return budget(h, n, g, L, p, frac_ndim, floor, area, rsds, dd, leaf)

    rates.light_budget = watched
    i = c.mortality.index("slow_growth_forclim")
    rule = r.model.mort[i]

    def counted(R, drv, p):
        h, n, L, nd, floor, area, rsds, dd, leaf = seen["at"]
        d, w = drv["dbh"], p["_young_w"]
        fh = rates.f_h(h, p["h_max"], p["s_min"] + p["s_e1"] * (1 - L))
        inc = rates.dbh_increment(d, h, p["h_max"], fh, p["kg_g1"], jnp.ones_like(h))

        def cut(light, drought=False):
            q = drv | {"f_drought": jnp.ones_like(h)} if drought else drv
            one = lambda how: grow(h, light, q, p, c.combine, how, c.wet_combine)[1]  # noqa: E731
            return w * one("saturating") + (1 - w) * one(c.light_curve)

        now = cut(L)
        vigour = jnp.where(now * inc > 1e-9, dd / jnp.maximum(now * inc, 1e-9), 1.0)

        def stopped(x, wood=True):
            got = inc * x * vigour
            s = budget(h, n, fh * got, L, p, nd, floor, area, rsds, got, leaf) ** (w * L + (1 - w)) if wood else 1.0
            return (got * s < rates.SLOW_DD) | (x * s < rates.STRESS_R)

        full = jnp.ones_like(L)
        light, dry, wood = ~stopped(cut(full)), ~stopped(cut(L, True)), ~stopped(now, False)
        both, lit_wet = ~stopped(cut(full), False), ~stopped(cut(full, True))
        several = light.astype(int) + dry + wood > 1
        code = jnp.select([several, light, dry, wood, both, lit_wet], [4, 1, 2, 3, 5, 6], 7)
        old = drv["slow_years"] >= rates.SLOW_YEARS
        code = jnp.where(old, code, 0)
        was = rates.light_response_94
        rates.light_response_94 = lambda x, k: curve_at(x, k, 0.05)
        five = old & ~stopped(cut(L))
        rates.light_response_94 = was
        size = jnp.clip(jnp.digitize(d, jnp.asarray(SIZES)) - 1, 0, len(SIZES) - 2)
        lit = jnp.digitize(L, jnp.asarray(LIGHTS[1:-1]))
        at = ((p["kind_id"].astype(int) * (len(SIZES) - 1) + size) * (len(LIGHTS) - 1) + lit) * len(CAUSES) + code
        on = (n > 0) & (d >= SIZES[0]) & (d < SIZES[-1])
        m = T * (len(SIZES) - 1) * (len(LIGHTS) - 1) * len(CAUSES)
        tally = lambda q: jnp.zeros(m, jnp.int32).at[at.ravel()].add((on & q).ravel().astype(jnp.int32))  # noqa: E731
        wrong = (on & (stopped(now) != (drv["slow_years"] > 0))).sum()
        jax.debug.callback(add, tally(full > 0), tally(five), wrong)
        return rule(R, drv, p)

    def add(a, b, wrong):
        for k, v in (("stop", a), ("five", b), ("wrong", wrong)):
            SUM[k] = SUM.get(k, 0) + np.asarray(v, np.int64)

    r.model.mort[i] = counted


class Book(night.Book):
    def told(self):
        import jax

        jax.effects_barrier()
        out = super().told() | {k: np.array(v) for k, v in SUM.items()}
        SUM.clear()
        return out


def stops(folder):
    zs = [np.load(p) for p in sorted(Path(folder).glob("stops*/book.npz"))]
    names = [str(t) for t in zs[0]["taxa"]]
    shape = (len(names), len(SIZES) - 1, len(LIGHTS) - 1, len(CAUSES))
    print(f"{len(zs)} runs; judged otherwise than the model did: {sum(int(z[f'wrong_{y}']) for z in zs for y in z['years'][1:])} tree-years")
    for a, b in ((0, 300), (300, 1000)):
        each = [sum(z[f"stop_{y}"] for y in range(a + 100, b + 1, 100)).reshape(shape) for z in zs]
        five = sum(z[f"five_{y}"] for z in zs for y in range(a + 100, b + 1, 100)).reshape(shape)
        tot = sum(each)
        print(f"\nyears {a} to {b}, trees of 4 to 20 cm: stopped three years or more, % (each seed); of the stopped, % that would grow if given back: {', '.join(CAUSES[1:])} | would grow if light stopped growth at 5 % for its class 9 part")
        for k in SHOW:
            i = names.index(k)
            s = lambda t: 100 * t[i][..., 1:].sum() / max(t[i].sum(), 1)  # noqa: B023, E731
            one = tot[i][..., 1:].sum((0, 1))
            print(f"  {k:6s} {' '.join(f'{s(t):3.0f}' for t in each)} of {tot[i].sum() / len(zs):9.0f} tree-years | " + " ".join(f"{100 * v / max(one.sum(), 1):5.1f}" for v in one) + f" | {100 * five[i].sum() / max(one.sum(), 1):5.1f}")
        for k in ("oak", "elm", "beech"):
            i = names.index(k)
            print(f"  {k} by size, stopped % and light alone % of those: " + "; ".join(f"{SIZES[j]:.0f}-{SIZES[j + 1]:.0f} cm {100 * tot[i][j][:, 1:].sum() / max(tot[i][j].sum(), 1):.0f}, {100 * tot[i][j][:, 1].sum() / max(tot[i][j][:, 1:].sum(), 1):.0f}" for j in range(len(SIZES) - 1)))
            print(f"  {k} by light at its crown, share of trees and stopped %: " + "; ".join(f"{100 * LIGHTS[j]:.3g}-{min(100, 100 * LIGHTS[j + 1]):.3g} % {100 * tot[i][:, j].sum() / max(tot[i].sum(), 1):.0f}, {100 * tot[i][:, j, 1:].sum() / max(tot[i][:, j].sum(), 1):.0f}" for j in range(len(LIGHTS) - 1)))


def main():
    if sys.argv[1] == "stops":
        return stops(sys.argv[2])
    see = "--stops" in sys.argv
    if see:
        sys.argv.remove("--stops")
        night.Book = Book
    was = night.knock_out

    def all_of(r, names, which):
        was(r, names, which)
        knock_out(r, names, which)
        if see:
            watch(r, names)

    night.knock_out = all_of
    night.main()


if __name__ == "__main__":
    main()
