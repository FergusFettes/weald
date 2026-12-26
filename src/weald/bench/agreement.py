"""Agreement and patterns: measured, with seed-to-seed spread, never asserted equal."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from ..ground.contract import Grid, SiteClass
from ..ground.synthetic import SyntheticGround
from ..observe import table as obs
from ..processes import rates
from ..taxa.library import load as load_taxa
from .common import (
    PROBES,
    SEED_RAIN,
    Collector,
    Result,
    british_sites,
    gradient_sites,
    probe_ground,
    runner,
    timer,
)
from .harness import score
from .patterns import CLOSED_BA, LATE, MID, PIONEERS, gradient_targets

STAGE = {**{t: 0 for t in PIONEERS}, **{t: 1 for t in MID}, **{t: 2 for t in LATE}}


def batch_table(run, years, seeds, col: Collector | None = None, **kw):
    _, raw, area = run.run_batch(years, seeds=seeds, **kw)
    if col is not None:
        col.watch(raw)
    return pd.concat([run.table(raw[b], area[b], years, member=b) for b in range(len(seeds))])


def site_stats(df: pd.DataFrame, last: int) -> pd.DataFrame:
    """Per (member, site row): basal area, stems, dominant taxon, averaged over the last years."""
    df = df[df["year"] > df["year"].max() - last]
    per = df.groupby(["member", "y", "taxon"], observed=True)[["ba_m2ha", "stems_ha"]].mean().reset_index()
    tot = per.groupby(["member", "y"])[["ba_m2ha", "stems_ha"]].sum()
    idx = per.groupby(["member", "y"])["ba_m2ha"].idxmax()
    dom = per.loc[idx].set_index(["member", "y"])
    tot["dominant"] = np.where(dom["ba_m2ha"] > 0.5, dom["taxon"], "none")
    tot["n_taxa"] = per[per["ba_m2ha"] > 0.5].groupby(["member", "y"]).size().reindex(tot.index, fill_value=0)
    return tot.reset_index()


def taxon_shares(df: pd.DataFrame, last: int) -> pd.DataFrame:
    """Per site row: each taxon's share of basal area (mean over members and the last years) and the
    effective number of taxa, exp of the Shannon index of those shares."""
    df = df[df["year"] > df["year"].max() - last]
    ba = df.groupby(["y", "taxon"], observed=True)["ba_m2ha"].sum().unstack(fill_value=0.0)
    share = ba.div(ba.sum(1).where(ba.sum(1) > 0), axis=0).fillna(0.0)
    p = share.where(share > 0)
    n_eff = np.exp(-(p * np.log(p)).sum(1)).where(ba.sum(1) > 0, 0.0)
    return share.add_prefix("share_").assign(n_eff=n_eff)


def top_shares(row, k=4):
    s = row.filter(like="share_").sort_values(ascending=False)
    return ", ".join(f"{n[6:]} {v:.0%}" for n, v in s.head(k).items() if v >= 0.005) or "none"


def mode_share(x):
    v = pd.Series(x).value_counts()
    return v.index[0], float(v.iloc[0] / len(x))


def compare(col, suite, names, A, B, label_a, label_b, rt):
    """Rows comparing arm B against arm A per site, for basal area, stems and dominant."""
    for i, name in enumerate(names):
        a, b = A[A["y"] == i], B[B["y"] == i]
        for q, unit in (("ba_m2ha", "basal area m2/ha"), ("stems_ha", "stems /ha"), ("n_taxa", "taxa > 0.5 m2/ha")):
            sd = float(np.sqrt(0.5 * (a[q].var(ddof=1) + b[q].var(ddof=1)))) if len(a) > 1 else None
            col.add(Result("agreement", suite, f"{name}: {label_b} vs {label_a}", f"{unit} (b - a)",
                           float(b[q].mean() - a[q].mean()), spread=sd, n=len(a), a=float(a[q].mean()),
                           b=float(b[q].mean()), runtime_s=rt))
        da, sa = mode_share(a["dominant"])
        db, sb = mode_share(b["dominant"])
        col.add(Result("agreement", suite, f"{name}: {label_b} vs {label_a}", "dominant (a | b)",
                       f"{da} ({sa:.0%}) | {db} ({sb:.0%})", n=len(a), note="same" if da == db else "differs"))


def bins_vs_individuals(col: Collector, quick=False):
    patches, seeds, years = (4, [1, 2], 150) if quick else (16, [1, 2, 3, 4], 400)
    g, names = probe_ground(patches)
    for suite, kw in (("bins_vs_individuals", {}), ("bins_vs_individuals, ramp stress", dict(mortality=V02["mortality"]))):
        with timer() as t:
            A = site_stats(batch_table(runner("bins", g, seed_rain=SEED_RAIN, observe="row", **kw), range(years), seeds, col), 100)
            B = site_stats(batch_table(runner("individuals", g, seed_rain=SEED_RAIN, observe="row", **kw), range(years), seeds,
                                       col), 100)
        compare(col, suite, names, A, B, "bins", "individuals", t["s"])


def one_axis(col: Collector, quick=False):
    patches, seeds, years = (4, [1, 2], 150) if quick else (8, [1, 2, 3], 400)
    g, names = probe_ground(patches)
    with timer() as t:
        base = site_stats(batch_table(runner("bins", g, seed_rain=SEED_RAIN, observe="row"), range(years), seeds, col), 100)
    variants = {
        "soil tracked": dict(rec_kw={"ground": {"soil": "tracked", "water": "supplied"}}),
        "water tracked": dict(rec_kw={"ground": {"soil": "supplied", "water": "tracked"}}),
        "expected densities": dict(number="expected"),
        "drought off": dict(rec_kw={"off": ["drought"]}),
        "v0 drought (AET/PET, one bucket)": dict(drivers="degree_day_drought"),
        "base status off": dict(rec_kw={"off": ["base"]}),
        "drought gate on top-layer fraction (LPJ-GUESS)": dict(est_gate="top_fraction"),
        "LPJ-GUESS drought scale (v0.2)": dict(drought_scale="lpjguess"),
        "ramp stress mortality (v0.2)": dict(mortality=V02["mortality"]),
        "stress floor applied past the dbh cap": dict(stress_capped="apply"),
        "cube_root combine (ForClim)": dict(combine="cube_root"),
        "multiplicative combine (JABOWA)": dict(combine="multiplicative"),
    }
    for label, kw in variants.items():
        with timer() as t2:
            rk = kw.pop("rec_kw", None)
            B = site_stats(batch_table(runner("bins", g, rec_kw=rk, seed_rain=SEED_RAIN, observe="row", **kw),
                                       range(years), seeds, col), 100)
        compare(col, "one_axis", names, base, B, "baseline", label, t["s"] + t2["s"])


def gradient(col: Collector, quick=False, label=None, ground=None, **kw):
    patches, seeds, years = (4, [1, 2], 300) if quick else (8, [1, 2, 3], 800)
    sites, axes = gradient_sites(quick)
    g = SyntheticGround.sites(sites, patches=patches, **(ground or {}))
    suite = f"gradient {label}" if label else "gradient"
    with timer() as t:
        df = batch_table(runner("bins", g, observe="row", **({"seed_rain": SEED_RAIN} | kw)), range(years), seeds, col)
    st = site_stats(df, 100)
    shares = taxon_shares(df, 100)
    tss = steady_times(df)
    rows = []
    for i, s in enumerate(sites):
        a = st[st["y"] == i]
        dom, share = mode_share(a["dominant"])
        ts = tss[tss["y"] == i]["t_ss"].iloc[0]
        rows.append({"set": "grid", **s, "ba": a["ba_m2ha"].mean(), "ba_sd": a["ba_m2ha"].std(ddof=1), "stems": a["stems_ha"].mean(),
                     "dominant": dom, "dom_freq": share, "n_taxa": a["n_taxa"].mean(),
                     "n_eff": shares.loc[i, "n_eff"], "top": top_shares(shares.loc[i]),
                     "t_ss": ts, **shares.loc[i].filter(like="share_").to_dict()})
    grid = pd.DataFrame(rows)
    col.gradients[label or "default"] = grid
    res, summ = score(df, gradient_targets(sites))
    col.add(Result("agreement", suite, f"{len(sites)} sites x {patches} patches x {len(seeds)} seeds, {years} yr",
                   "pattern targets met", summ["score"], summ["n_targets"], runtime_s=t["s"],
                   note=f"huber points {summ['huber']}; " + "; ".join(
                       f"{r.target}: {r.value if isinstance(r.value, str) else round(r.value, 1)} {'ok' if r.in_range else 'miss'}"
                       for r in res.itertuples())))
    brit = grid[grid["set"] == "british"]
    for d, gb in brit.groupby("soil_depth"):
        closed = gb[gb["ba"] >= CLOSED_BA]
        col.add(Result("agreement", suite, f"Britain 550-700 mm, 8-11 C, {d:g} m soil",
                       f"sites with closed forest (BA >= {CLOSED_BA:g})", len(closed), len(gb),
                       note=f"BA {gb['ba'].min():.0f}-{gb['ba'].max():.0f}; "
                            + ", ".join(f"{k} {v}" for k, v in gb["dominant"].value_counts().items())))
    grid = grid[grid["set"] != "british"]
    forest = grid[grid["ba"] > 1]
    dry = grid[(grid["precip"] == grid["precip"].min()) & (grid["t_mean"] > grid["t_mean"].min())]
    col.add(
        Result("agreement", suite, "all sites", "sites with forest (BA > 1)", len(forest), len(grid)),
        Result("agreement", suite, "forested sites", "median time to steady state, yr",
               float(forest["t_ss"].median()) if len(forest) else None,
               note=f"{int(forest['t_ss'].isna().sum())} forested sites not steady within the run"),
        Result("agreement", suite, "all sites", "distinct dominants", grid["dominant"].nunique(),
               note=", ".join(f"{k} {v}" for k, v in grid["dominant"].value_counts().items())),
        Result("agreement", suite, "all sites", "mean basal area m2/ha", float(grid["ba"].mean())),
        Result("agreement", suite, "driest precip, above the coldest temp", "mean basal area m2/ha",
               float(dry["ba"].mean()), n=len(dry),
               note=", ".join(f"{k} {v}" for k, v in dry["dominant"].value_counts().items())),
    )


V03_WATER = dict(drought_index="supply_pet", gdd_scale="lpjguess")
WATER = {
    "v0.3": (V03_WATER, {"pet": "degree"}),
    "v0.3 + Thornthwaite PET": (V03_WATER, {}),
    "ForClim balance": (dict(gdd_scale="lpjguess"), {}),
    "two-layer + Thornthwaite, annual AET/PET": (dict(drought_index="annual_supply", gdd_scale="lpjguess"), {}),
}


def water_balance(col: Collector, quick=False):
    """The four water balances, each with the LPJ-GUESS degree-day minima; the default (ForClim balance with
    kDDMin) is the main gradient, so the last step is kDDMin alone."""
    for label, (kw, ground) in WATER.items():
        gradient(col, quick, label=label, ground=ground, **kw)


LOW_SEED = 0.02


def gradient_low_seed(col: Collector, quick=False):
    """The default gradient with external seed rain of 0.02 seeds/m2/yr per taxon: dominants are reported
    at two seed levels, since the seed supply of British woods is not sourced."""
    gradient(col, quick, label=f"rain {LOW_SEED:g}", seed_rain=LOW_SEED)


RULES = ("cube_root", "multiplicative", "geometric_light_outside")


def combine_rules(col: Collector, quick=False):
    """The gradient under the other growth-limit rules; the default rule is the main gradient."""
    for rule in RULES:
        gradient(col, quick, label=rule, combine=rule)


V02 = dict(drought_scale="lpjguess", mortality=("background_max_age", "slow_growth_stress", "cold_dieback", "flood_stress"))
EFFECTS = {
    "v0.2": V02,
    "+kDrTol only": dict(mortality=V02["mortality"]),
    "+ForClim stress only": dict(drought_scale="lpjguess"),
}


def v03_effects(col: Collector, quick=False):
    """v0.3's two changes separated, on v0.3's water; "v0.3" in water_balance is both."""
    for label, kw in EFFECTS.items():
        gradient(col, quick, label=label, ground={"pet": "degree"}, **V03_WATER, **kw)


def with_trait(lib, taxon, trait, value):
    taxa = {n: dict(t) for n, t in lib.taxa.items()}
    taxa[taxon][trait] = taxa[taxon][trait] | {"value": value}
    return type(lib)(lib.name, taxa)


def kdrtol_choices(col: Collector, quick=False):
    """Oak as Q. petraea, and the low and high ends of the three prior kDrTol values, on the gradient."""
    lib = load_taxa("british15")
    cases = {"oak = Q. petraea (0.33)": ("oak", 0.33), "juniper 0.33": ("juniper", 0.33),
             "juniper 0.45": ("juniper", 0.45), "holly 0.25": ("holly", 0.25), "holly 0.37": ("holly", 0.37),
             "goat willow 0.08": ("willow", 0.08), "goat willow 0.25": ("willow", 0.25)}
    for label, (t, v) in cases.items():
        gradient(col, quick, label=f"kdrtol {label}", lib=with_trait(lib, t, "kdrtol", v))


def steady_times(df: pd.DataFrame, window=50, final=200, tol=0.1) -> pd.DataFrame:
    """Per site, on the mean over seeds: the first year after which the 50-yr running mean of basal
    area stays within tol of its mean over the last `final` years."""
    tot = df.groupby(["y", "year"])["ba_m2ha"].sum().reset_index()
    tot["ba_m2ha"] /= df["member"].nunique()
    tot["member"] = -1
    out = []
    for (m, y), s in tot.groupby(["member", "y"]):
        v = s.sort_values("year")["ba_m2ha"].rolling(window, min_periods=1).mean().to_numpy()
        fin = v[-final:].mean()
        if fin < 1:
            out.append((m, y, np.nan))
            continue
        bad = np.abs(v - fin) > tol * fin
        last_bad = np.nonzero(bad)[0]
        t = 0 if len(last_bad) == 0 else int(last_bad[-1] + 1)
        out.append((m, y, float(t) if t < len(v) - final else np.nan))
    return pd.DataFrame(out, columns=["member", "y", "t_ss"])


def kendall(x, y):
    """Kendall tau-b."""
    dx = np.sign(x[:, None] - x[None, :])
    dy = np.sign(y[:, None] - y[None, :])
    iu = np.triu_indices(len(x), 1)
    dx, dy = dx[iu], dy[iu]
    den = np.sqrt((dx != 0).sum() * (dy != 0).sum())
    return float((dx * dy).sum() / den) if den else np.nan


def succession(col: Collector, quick=False):
    patches, seeds, years = (8, [1, 2], 300) if quick else (16, [1, 2, 3, 4], 600)
    g, _ = probe_ground(patches, names=["mesic"])
    with timer() as t:
        df = batch_table(runner("bins", g, seed_rain=SEED_RAIN, observe="row"), range(years), seeds, col)
    per = obs.aggregate(df, by=("taxon", "year"))
    tot = per.groupby("year")["ba_m2ha"].transform("sum")
    per["share"] = per["ba_m2ha"] / tot.where(tot > 0, 1)
    peak = per.loc[per.groupby("taxon")["share"].idxmax()].set_index("taxon")
    peak = peak[peak["share"] > 0.02].sort_values("year")
    ranks = [STAGE.get(tx, 1) for tx in peak.index]
    tau = kendall(peak["year"].to_numpy(), np.array(ranks)) if len(peak) > 2 else np.nan
    col.add(Result("agreement", "succession", "mesic site from bare ground", "Kendall tau, peak year vs stage", tau,
                   n=len(seeds), runtime_s=t["s"],
                   note="peaks: " + ", ".join(f"{tx} {int(r.year)} ({r.share:.0%})" for tx, r in peak.iterrows())))


UPLAND = SiteClass("upland", wetness=0.1, base_status=0.4, soil_depth=0.8)
RIPARIAN = SiteClass("riparian", wetness=0.5, flood_days=40.0, base_status=0.8, soil_depth=1.5, scour=0.03)


def founders(run, st, per_m2=0.01, bin_=10):
    """Whole-stem founders of every taxon in every stand with area, about per_m2 stems per m2."""
    area = np.asarray(st["frac"]) * run.model.cell_area
    k = np.maximum(np.round(area * per_m2), 1.0) * (area > 0)
    n = np.zeros(st["n"].shape)
    n[..., bin_] = k[..., None]
    return st | {"n": jnp.asarray(n)}


def rare_class(col: Collector, quick=False):
    """A riparian strip at 1 % of every 1 ha cell, with its own flood days, base status, soil depth and
    scour, on a landscape with 2Dt seed dispersal. No seed rain: every taxon starts as founders.
    Does the riverbank specialist persist, and how many taxa does a cell keep?"""
    n, seeds, years = (8, [1, 2, 3], 300) if quick else (16, list(range(8)), 600)
    lib = load_taxa("british15+riparian")
    spec = lib.names.index("white_willow")
    res = {}
    with timer() as t:
        for label, strip in (("upland only", 0.0), ("with 1% riparian strip", 0.01)):
            g = SyntheticGround(Grid(n, n, 100.0), t_mean=9.0, precip=750.0, classes=(UPLAND, RIPARIAN),
                                site_fraction=np.array([1 - strip, strip]))
            run = runner("bins", g, lib=lib, dispersal="two_dt", edges="wrapped", support_m=300.0)
            st0 = founders(run, run.init_state())
            fn = jax.jit(jax.vmap(run._scan_impl, in_axes=(0, None, None, None, 0, None)))
            state = jax.tree.map(lambda x: jnp.broadcast_to(x, (len(seeds),) + x.shape), st0)
            for start in range(0, years, run.chunk):
                yrs = range(start, min(start + run.chunk, years))
                state, (raw, _) = fn(state, run.forcing(yrs), jnp.arange(yrs.start, yrs.stop), run.params,
                                     jnp.asarray(seeds, jnp.uint32), run.gcell)
                col.watch(np.asarray(raw))
            stems = np.asarray(state["n"]).sum(-1)  # (seed, y, x, class, taxon)
            alive = stems.sum(-2) > 0  # (seed, y, x, taxon)
            res[label] = {"spec": alive[..., spec].mean((1, 2)), "taxa": alive.sum(-1).mean((1, 2))}
    a, b = res["upland only"], res["with 1% riparian strip"]
    sd = lambda x, y: float(np.sqrt(0.5 * (x.var(ddof=1) + y.var(ddof=1))))  # noqa: E731
    case = f"{n}x{n} cells of 1 ha, 2Dt dispersal, strip 1% (100 m2), {len(seeds)} seeds, {years} yr, founders only"
    col.add(
        Result("agreement", "rare_class", case, "white willow: share of cells where it persists (b - a)",
               float(b["spec"].mean() - a["spec"].mean()), a=float(a["spec"].mean()), b=float(b["spec"].mean()),
               spread=sd(a["spec"], b["spec"]), n=len(seeds), runtime_s=t["s"],
               note="riparian class: wetness 0.5, 40 flood days, base 0.8, 1.5 m soil, scour 0.03/yr"),
        Result("agreement", "rare_class", case, "taxa persisting per cell (b - a)",
               float(b["taxa"].mean() - a["taxa"].mean()), a=float(a["taxa"].mean()), b=float(b["taxa"].mean()),
               spread=sd(a["taxa"], b["taxa"]), n=len(seeds), note=f"of {len(lib.names)} taxa founded"),
    )


def draws(col: Collector, quick=False):
    """Whole stems by stochastic rounding against binomial and Poisson draws: runtime and spread."""
    patches, seeds, years = (2, list(range(4)), 60) if quick else (4, list(range(6)), 150)
    g, names = probe_ground(patches)
    arms, secs = {}, {}
    for d in ("round", "binomial"):
        run = runner("bins", g, seed_rain=SEED_RAIN, observe="row", draws=d)
        run.run_batch(range(run.chunk), seeds=seeds)  # compile
        with timer() as t:
            _, raw, area = run.run_batch(range(years), seeds=seeds)
        secs[d] = t["s"]
        col.watch(raw)
        df = pd.concat([run.table(raw[b], area[b], range(years), member=b) for b in range(len(seeds))])
        arms[d] = site_stats(df, 100)
    col.add(Result("agreement", "draws", f"{len(names)} sites x {patches} patches x {len(seeds)} seeds, {years} yr",
                   "runtime s (binomial / round)", secs["binomial"] / secs["round"], a=secs["round"], b=secs["binomial"],
                   note="compiled run, compile excluded"))
    A, B = arms["round"], arms["binomial"]
    for i, name in enumerate(names):
        for q, unit in (("ba_m2ha", "basal area"), ("stems_ha", "stems")):
            sa, sb = A[A["y"] == i][q].std(ddof=1), B[B["y"] == i][q].std(ddof=1)
            col.add(Result("agreement", "draws", f"{name}", f"seed sd of {unit} (binomial / round)",
                           float(sb / sa) if sa > 0 else None, a=float(sa), b=float(sb), n=len(seeds),
                           note=f"means {A[A['y'] == i][q].mean():.4g} | {B[B['y'] == i][q].mean():.4g}"))


DEFAULT = ("drought_indices", "gradient", "gradient_low_seed")
FULL = DEFAULT + ("seed_supply", "disturbance", "water_balance", "stress_sources", "bins_vs_individuals", "v03_effects", "kdrtol_choices",
                  "combine_rules", "succession", "one_axis", "rare_class", "draws", "prior_ranking")


def run_one(col: Collector, name: str, quick=False):
    try:
        globals()[name](col, quick)
    except Exception as e:
        col.add(Result("agreement", name, "-", "-", None, status="failed", note=repr(e)[:300]))


def run_all(col: Collector, quick=False, full=False):
    for name in FULL if full else DEFAULT:
        run_one(col, name, quick)


def drought_indices(col: Collector, quick=False):
    """The two drought indices against alpha_min, on the moist class of the driest gradient sites
    (bare-ground demand, the supplied water run): what each taxon's gate sees."""
    from ..processes import water

    sites = [{"t_mean": t, "precip": 250, "soil_depth": d} for t in (8.0, 13.0) for d in (0.3, 1.2)]
    sites += [{"t_mean": t, "precip": p, "soil_depth": d} for t, p in ((10.0, 550), (9.5, 600), (9.0, 700))
              for d in (0.3, 0.5, 1.0)]
    sites += [{**PROBES[k], "soil_depth": 1.2} for k in ("dry", "mesic", "warm")]
    sites += [{"t_mean": t, "precip": p, "soil_depth": 1.0} for t, p in ((9.2, 784), (9.7, 597))]  # Basel, Sion
    g = SyntheticGround.sites(sites)
    f = {k: v[0] for k, v in g.forcing(range(1)).items()}
    lib = load_taxa("british15")
    root = lib.value("root_depth")
    amin = 1 - lib.value("kdrtol")
    lpj = lib.value("alpha_min")
    c = 1  # moist class
    w1, w2, depth = f["swc_top"][..., c, :], f["swc_sub"][..., c, :], f["soil_depth"][..., c]
    swi = water.soil_water_index(w1[..., None, :], w2[..., None, :], depth[..., None], root,
                                 f["tas"][..., None, :], f["pet"][..., None, :], f["pr"][..., None, :])
    top = water.top_fraction(w1, depth[..., None], f["tas"])
    tm = f["aet_pet_tm"][..., c]
    g0 = SyntheticGround.sites(sites, pet="degree")
    f0 = {k: v[0] for k, v in g0.forcing(range(1)).items()}
    swi0 = water.soil_water_index(f0["swc_top"][..., c, :][..., None, :], f0["swc_sub"][..., c, :][..., None, :],
                                  depth[..., None], root, f0["tas"][..., None, :], f0["pet"][..., None, :],
                                  f0["pr"][..., None, :])
    for i, s in enumerate(sites):
        name = f"{s['t_mean']} C, {s['precip']} mm, {s['soil_depth']} m"
        y = (i, 0)
        col.add(Result("agreement", "drought_indices", name, "ForClim annual AET/PET (Thornthwaite PET)", float(tm[y]),
                       note=f"PET {f['pet'][y].sum():.0f} mm (v0.3 degree PET {f0['pet'][y].sum():.0f}); "
                            f"v0.3 index {swi0[y].min():.2f}-{swi0[y].max():.2f}; gate (1 - kDrTol) passed by: "
                            + ", ".join(t for t, a in zip(lib.names, amin) if tm[y] >= a)))
    for i, s in enumerate(sites):
        name = f"{s['t_mean']} C, {s['precip']} mm, {s['soil_depth']} m"
        y = (i, 0)
        passes = [t for t, v, a in zip(lib.names, swi[y], amin) if v >= a]
        passes_lpj = [t for t, v, a in zip(lib.names, swi[y], lpj) if v >= a]
        col.add(Result("agreement", "drought_indices", name, "supply/PET index, range over taxa",
                       f"{swi[y].min():.2f}-{swi[y].max():.2f}", note="gate (1 - kDrTol) passed by: " + ", ".join(passes) + "; LPJ-GUESS scale: " + ", ".join(passes_lpj)),
                Result("agreement", "drought_indices", name, "top-layer fraction (LPJ-GUESS awcont)",
                       float(top[y]), note="LPJ-GUESS drought_tolerance passed by: " + ", ".join(
                           t for t, a in zip(lib.names, lpj) if top[y] >= a)))


def stress_sources(col: Collector, quick=False):
    """Individuals at the probes after a run: which test makes trees slow, and how many large trees
    (past 0.8 of h_max) are on the 0.03 cm floor; past X_MAX they are exempt by default."""
    patches, years = (4, 150) if quick else (16, 400)
    g, names = probe_ground(patches)
    run = runner("individuals", g, seed_rain=SEED_RAIN, observe="row")
    with timer() as t:
        st, _, _ = run.run(range(years), seed=1)
        f = {k: jnp.asarray(v[0]) for k, v in run.forcing(range(years - 1, years)).items()}
        n, x, floor, low_r = (np.asarray(a) for a in run.model.stress_terms(st, f, run.params))
    slow3 = np.asarray(st["slow"]) >= rates.SLOW_YEARS
    ha = patches * g.grid.cell_m ** 2 / 1e4
    for i, name in enumerate(names):
        a = n[i] > 0
        big = a & (x[i] >= 0.8)
        capped = a & (x[i] >= rates.X_MAX)
        col.add(
            Result("agreement", "stress_sources", name, "live stems: slow by floor only | by R only | both",
                   f"{(a & floor[i] & ~low_r[i]).sum()} | {(a & low_r[i] & ~floor[i]).sum()} | {(a & floor[i] & low_r[i]).sum()}",
                   n=int(a.sum()), runtime_s=t["s"]),
            Result("agreement", "stress_sources", name, "stems past 0.8 h_max: on the floor, below X_MAX (judged)",
                   int((big & floor[i] & (x[i] < rates.X_MAX)).sum()), n=int(big.sum())),
            Result("agreement", "stress_sources", name, "stems past X_MAX: on the floor (exempt)",
                   int((capped & floor[i]).sum()), n=int(capped.sum())),
            Result("agreement", "stress_sources", name, "stress deaths expected /ha/yr, large trees (>= 3 slow years)",
                   float(rates.STRESS_HAZARD * (big & slow3[i]).sum() / ha),
                   note=f"all stems: {rates.STRESS_HAZARD * (a & slow3[i]).sum() / ha:.1f} /ha/yr"),
        )


def prior_ranking(col: Collector, quick=False):
    """Each prior constant at the low and high end of its stated range, at the probes and two water-limited
    British sites, against the
    seed spread of the default. Ranks which priors to source first; nothing is tuned."""
    from contextlib import contextmanager

    from .. import provenance as P
    from ..ground import synthetic
    from ..processes import water

    mods = {"rates": rates, "water": water, "synthetic": synthetic}

    @contextmanager
    def patched(name, value):
        mod, attr = name.split(".")
        if mod == "config":
            yield {attr: value}
            return
        if name == "rates.EST_CAP":
            yield {"est_cap": value}
            return
        old = getattr(mods[mod], attr)
        setattr(mods[mod], attr, type(old)(value))
        try:
            yield {}
        finally:
            setattr(mods[mod], attr, old)

    patches, seeds, years = (4, [1, 2], 150) if quick else (8, [1, 2, 3], 400)
    sites = PROBES | {"britain 0.5 m": {"t_mean": 9.5, "precip": 600, "soil_depth": 0.5},
                      "britain 1 m": {"t_mean": 11.0, "precip": 550, "soil_depth": 1.0}}
    names = list(sites)
    g = SyntheticGround.sites([sites[n] for n in names], patches=patches)
    base = site_stats(batch_table(runner("bins", g, seed_rain=SEED_RAIN, observe="row"), range(years), seeds, col), 100)
    rec = P.records()["constants"]
    rows = []
    for name, r in rec.items():
        if r.get("status") != "assumed" or "range" not in r:
            continue
        for end, value in zip(("low", "high"), r["range"]):
            with timer() as t, patched(name, value) as kw:
                gg = SyntheticGround.sites([sites[n] for n in names], patches=patches)
                B = site_stats(batch_table(runner("bins", gg, seed_rain=SEED_RAIN, observe="row", **kw), range(years),
                                           seeds, col), 100)
            for i, site in enumerate(names):
                a, b = base[base["y"] == i], B[B["y"] == i]
                sd = float(np.sqrt(0.5 * (a["ba_m2ha"].var(ddof=1) + b["ba_m2ha"].var(ddof=1))))
                d = float(b["ba_m2ha"].mean() - a["ba_m2ha"].mean())
                rows.append({"name": name, "end": end, "value": value, "site": site, "d_ba": d, "sd": sd,
                             "z": abs(d) / sd if sd > 0 else (np.inf if d else 0.0),
                             "dom_a": mode_share(a["dominant"])[0], "dom_b": mode_share(b["dominant"])[0],
                             "runtime_s": t["s"]})
    df = pd.DataFrame(rows)
    col.prior_ranking = df
    rank = (df.assign(dom_changed=df["dom_a"] != df["dom_b"])
              .groupby("name").agg(max_z=("z", "max"), max_abs_d_ba=("d_ba", lambda x: float(np.abs(x).max())),
                                   dominant_changes=("dom_changed", "sum"))
              .sort_values(["dominant_changes", "max_z"], ascending=False))
    for i, (name, r) in enumerate(rank.iterrows(), 1):
        worst = df[df["name"] == name].sort_values("z", ascending=False).iloc[0]
        col.add(Result("agreement", "prior_ranking", f"{i}. {name}", "max |dBA| / seed sd over probes and ends",
                       float(r["max_z"]), n=len(seeds),
                       note=f"max |dBA| {r['max_abs_d_ba']:.1f} m2/ha ({worst['site']}, {worst['end']} {worst['value']}); "
                            f"dominant changes {int(r['dominant_changes'])} of {2 * len(names)}"))


SEED_SITES = british_sites() + [{"t_mean": 10.5, "precip": 850, "soil_depth": 1.2, "set": "mesic"},
                                 {"t_mean": 9.0, "precip": 850, "soil_depth": 1.0, "set": "mesic"}]


def blocks(sites, side=8, gap=5, cell_m=30.0):
    """Each site as a side x side block of cells, blocks separated by `gap` rows of open water so that
    local seed stays in its site. Returns the ground and each grid row's site (-1 on water)."""
    from ..ground.contract import DEFAULT_CLASSES

    rows = len(sites) * (side + gap)
    site_of = np.full(rows, -1)
    t, p, d = (np.zeros((rows, side)) for _ in range(3))
    frac = np.zeros((rows, side, len(DEFAULT_CLASSES)))
    water = [c.treeless for c in DEFAULT_CLASSES].index(True)
    frac[..., water] = 1.0
    for i, s in enumerate(sites):
        r = slice(i * (side + gap), i * (side + gap) + side)
        site_of[r] = i
        t[r], p[r], d[r] = s["t_mean"], s["precip"], s["soil_depth"]
        frac[r] = 0.0
        frac[r, :, 1] = 1.0
    t[site_of < 0], p[site_of < 0], d[site_of < 0] = 9.0, 800.0, 1.0
    g = SyntheticGround(Grid(rows, side, cell_m), t_mean=t, precip=p, soil_depth=d, site_fraction=frac)
    return g, site_of


def per_site(df, site_of):
    """Row table to a site table: the mean over a site's rows, per member, year and taxon."""
    df = df.assign(y=site_of[df["y"].to_numpy()])
    df = df[df["y"] >= 0]
    return df.groupby(["member", "y", "year", "taxon"], observed=True)[["ba_m2ha", "stems_ha"]].mean().reset_index()


SEED_LEVELS = {f"rain {r:g}": dict(seed_rain=r) for r in (SEED_RAIN, 1.0, 0.3, 0.1, 0.02, 0.005)}


def seed_supply(col: Collector, quick=False):
    """British and mesic sites under external seed rain of 1 to 0.005 seeds/m2/yr per taxon, and with
    rain 1 for the first 50 years then local 2Dt dispersal only (each site an 8 x 8 block in water)."""
    seeds, years = ([1, 2], 300) if quick else ([1, 2, 3, 4, 5], 800)
    sites = SEED_SITES if not quick else SEED_SITES[-3:]
    runs = {label: (SyntheticGround.sites(sites, patches=4 if quick else 8), None, kw) for label, kw in SEED_LEVELS.items()}
    g, site_of = blocks(sites, side=4 if quick else 8)
    runs["founding then local"] = (g, site_of, dict(seed_rain=SEED_RAIN, seed_rain_years=50, dispersal="two_dt"))
    for label, (ground, rows, kw) in runs.items():
        with timer() as t:
            df = batch_table(runner("bins", ground, observe="row", **kw), range(years), seeds, col)
        if rows is not None:
            df = per_site(df, rows)
        st, sh, tss = site_stats(df, 100), taxon_shares(df, 100), steady_times(df)
        out = []
        for i, s in enumerate(sites):
            a = st[st["y"] == i]
            dom, freq = mode_share(a["dominant"])
            out.append({**s, "ba": a["ba_m2ha"].mean(), "ba_sd": a["ba_m2ha"].std(ddof=1), "dominant": dom,
                        "dom_freq": freq, "n_eff": sh.loc[i, "n_eff"], "top": top_shares(sh.loc[i]),
                        "t_ss": tss[tss["y"] == i]["t_ss"].iloc[0], **sh.loc[i].filter(like="share_").to_dict()})
        grid = pd.DataFrame(out)
        col.gradients[f"seed {label}"] = grid
        for name, gs in grid.groupby("set"):
            col.add(Result("agreement", "seed_supply", f"{label}: {name} sites", "effective number of taxa, mean",
                           float(gs["n_eff"].mean()), n=len(gs), runtime_s=t["s"],
                           note=f"BA {gs['ba'].mean():.1f} m2/ha; dominants "
                                + ", ".join(f"{k} {v}" for k, v in gs["dominant"].value_counts().items())
                                + f"; not steady {int(gs['t_ss'].isna().sum())}"))


INTERVALS = (100.0, 200.0, 300.0, 500.0, 1000.0, None)


def disturbance(col: Collector, quick=False):
    """Basal area, mixture and dominant against the patch-reset interval at the British and mesic sites,
    at two seed-rain levels."""
    seeds, years = ([1, 2], 300) if quick else ([1, 2, 3, 4, 5], 800)
    sites = SEED_SITES if not quick else SEED_SITES[-3:]
    g = SyntheticGround.sites(sites, patches=4 if quick else 8)
    for rain in (SEED_RAIN, 0.02):
        for iv in INTERVALS:
            label = f"interval {iv or 'none'}, rain {rain:g}"
            with timer() as t:
                df = batch_table(runner("bins", g, observe="row", seed_rain=rain, disturbance_interval=iv),
                                 range(years), seeds, col)
            st, sh = site_stats(df, 100), taxon_shares(df, 100)
            out = []
            for i, s in enumerate(sites):
                a = st[st["y"] == i]
                dom, freq = mode_share(a["dominant"])
                out.append({**s, "interval": iv, "rain": rain, "ba": a["ba_m2ha"].mean(), "ba_sd": a["ba_m2ha"].std(ddof=1),
                            "dominant": dom, "dom_freq": freq, "n_eff": sh.loc[i, "n_eff"], "top": top_shares(sh.loc[i])})
            grid = pd.DataFrame(out)
            col.gradients[f"disturbance {label}"] = grid
            for name, gs in grid.groupby("set"):
                col.add(Result("agreement", "disturbance", f"{label}: {name} sites", "mean basal area m2/ha",
                               float(gs["ba"].mean()), spread=float(gs["ba_sd"].mean()), n=len(gs), runtime_s=t["s"],
                               note=f"n_eff {gs['n_eff'].mean():.1f}; dominants "
                                    + ", ".join(f"{k} {v}" for k, v in gs["dominant"].value_counts().items())))
