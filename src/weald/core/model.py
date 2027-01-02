"""One model year over a lattice of stands, for the `bins` and `individuals` representations.

Leading axes are (..., ny, nx): a plain grid, or (tiles, th, tw) for a tiled run. Every operation
except dispersal is per stand, so the same code serves both. A stand is (cell, site class).

State
  bins:        n (..., C, T, K) stems per height bin, sizes fixed at the bin mids
  individuals: h, n, tx (..., C, M) height, alive (0/1), taxon of each tree slot; optional d0 (..., C, M), cm
               added to the allometric dbh, set when a stem is planted at a measured dbh
  both:        soil (..., C) soil maturity in years, frac (..., C) site fractions last applied
"""

from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import jax.scipy.special
import numpy as np

from ..ground.contract import DEFAULT_CLASSES, SiteClass
from ..processes import browse, ground_layer, rates, water
from ..processes.registry import get
from . import rng, spatial
from .spatial import (
    BIRD_HOPS,
    BIRD_SHARE,
    disperse,
    disperse_tiled,
    hop_kernel,
    kernels,
    tile,
    untile,
)

# process ids for keyed draws
P_MORT, P_GROW, P_RECRUIT, P_DIST, P_TRANSFER, P_EDIT, P_PLACE, P_FIRE, P_STORM, P_GROUND = 1, 2, 3, 4, 5, 6, 7, 8, 9, 10
P_EST_EVENT, P_SAPLING_DBH, P_SPREAD, P_SPROUT, P_VIGOUR = 11, 12, 13, 14, 15
P_LUMP, P_GAIN, P_TOLERANT = 16, 17, 18
P_INFECTION = (19, 20)  # rates.DISEASES order
P_ASH_POOL, P_ASH_PASSED = 21, 22
P_SPOT, P_SPOT_IN = 23, 24
ENTRY_SIZES = 5
ENTRY_OPEN_FLOOR = 0.5  # floor light below which an entry comes as one cohort; prior
MERGE_PASSES = 4
ENTRY_Z = (-1.3998, -0.5315, 0.0, 0.5315, 1.3998)  # means of the standard normal's quintiles
# Bins hold, per bin, the share of stems with 0, 1, ..., SLOW_YEARS or more consecutive slow years.
SLOW_CLASSES = rates.SLOW_YEARS + 1


def mix(n_a, s_a, n_b, s_b):
    """Stem-weighted mix of two slow-year distributions (..., A); 0 where there are no stems."""
    n_a, s_a, n_b, s_b = jax.lax.optimization_barrier((n_a, s_a, n_b, s_b))
    tot = n_a + n_b
    return jax.lax.optimization_barrier(jnp.where(tot[..., None] > 0, (n_a[..., None] * s_a + n_b[..., None] * s_b)
                                                  / jnp.where(tot > 0, tot, 1.0)[..., None], 0.0))


RIDE = ("dd_bar", "dd_n")  # per-stem quantities that classes carry with their stems, as the slow count


def _ride(state, slow):
    """slow (..., A) with RIDE's fields stacked after it, to move with stems as one; and their names."""
    ks = [k for k in RIDE if k in state]
    return (jnp.concatenate([slow] + [state[k][..., None].astype(slow.dtype) for k in ks], -1) if ks else slow), ks


def _land(state, packed, ks):
    """The fields _ride stacked, taken back off state's slow."""
    return ({"slow": packed[..., :SLOW_CLASSES]} | {k: packed[..., SLOW_CLASSES + i].astype(state[k].dtype) for i, k in enumerate(ks)}) if ks else {}


def _joined(state, n_old):
    """RIDE's fields where stems were added to classes since n_old, the newcomers with no growth to their name."""
    add = jnp.maximum(state["n"] - n_old, 0.0)
    return {k: mix(n_old, state[k][..., None], add, jnp.zeros_like(add)[..., None])[..., 0].astype(state[k].dtype) for k in RIDE if k in state}


def fresh(n):
    """All stems at 0 slow years."""
    return jnp.broadcast_to(jax.nn.one_hot(0, SLOW_CLASSES, dtype=n.dtype), n.shape + (SLOW_CLASSES,))
# Deaths by cause, each a part of "deaths" and never on top of it; causes go after "deaths", in this order. The yearly
# hazards (age and size, slow growth, cold, flood) share their deaths in proportion to their hazards.
CAUSES = ("felled", "burnt", "reset", "browsed", "age", "slow", "cold", "flood", "drought", "disease")
CAUSE_OF = {"background_max_age": "age", "slow_growth_forclim": "slow", "growth_table": "slow", "growth_size": "slow", "shade_light": "slow", "shade_young": "slow", "slow_young": "slow", "drought_young": "drought", "slow_growth_stress": "slow", "cold_dieback": "cold",
            "flood_stress": "flood", "elm_disease": "disease", "ash_dieback": "disease"}
# "seeds": seeds set per stand and year (the seed rule's: ripe crowns, where seed sets); "could": what ripe crowns would set
# in a year that lets them (neighbour blocks' seed, gated where it lands by seed_near).
# Light, with observe_light: "lit" crown area x the light at those crowns, per taxon (lit / ca: the light the taxon's
# crowns get); "floor" stand area x floor light and "gap" stand area with GAP_LIGHT or more at GAP_H, both in the first
# taxon's column only, so a sum over taxa is the stand's.
# observe_entry: counted entry link by link, a stand's sums a year: seed landed; young that seed would make; after the shared
# room; after the light (the door); after the fit (est_ok). "due" then follows the ground layer and treeless ground.
ENTRY = ("e_seed", "e_offer", "e_room", "e_light", "e_fit")
RAW = ("stems", "ba", "nh", "hmax", "ca", "recruits", "deaths", *CAUSES, "seeds", "could", "lit", "floor", "gap",
       "eaten", "offered", "grass", "bitten", "capped", "due", *ENTRY)
SLIVER = 0.1  # a slot counting for less of a tree than this is not the wood's top
CAPPED = 3.0  # counted entry within 5 % of est_max: seed past three halves
GAP_H, GAP_LIGHT = 5.0, 0.2  # m, share of open light: above the shrubs, about a 20 m clearing (light-under-oak-1.md)


def lc_by_rank(lc, shade_tol):
    """lc's own values, sorted, given out by shade_tol rank (most tolerant the lowest lc); ties share their values' mean."""
    vals, out = np.sort(lc), np.empty_like(lc)
    order = np.argsort(-shade_tol, kind="stable")
    for t in np.unique(shade_tol):
        at = np.flatnonzero(shade_tol[order] == t)
        out[order[at]] = vals[at].mean()
    return out


def _limiter(kind, a, b):
    """Limited slope of the stems across a class (stems per class), from the differences ahead and behind."""
    same = (a * b) > 0
    if kind == "minmod":
        return jnp.where(same, jnp.sign(a) * jnp.minimum(jnp.abs(a), jnp.abs(b)), 0.0)
    s1 = jnp.sign(a) * jnp.maximum(jnp.minimum(2 * jnp.abs(a), jnp.abs(b)), jnp.minimum(jnp.abs(a), 2 * jnp.abs(b)))
    return jnp.where(same, s1, 0.0)


@dataclass(frozen=True)
class Config:
    representation: str = "bins"  # bins | individuals. Bins overfill closed woods: a class moved whole to its mean never parts in size, so none goes slow (closed pine to 103 m2/ha in 200 yr, single trees 63-83); single trees for boxes, bins for national runs
    number: str = "whole"  # whole | expected
    draws: str = "round"  # whole stems by: round (stochastic rounding) | binomial (binomial and Poisson draws)
    n_bins: int = 40
    # stems leaving a class: centre (the class centre's growth rate) | face (traced back from the upper face)
    bin_flux: str = "face"
    # first (upwind: a share of each class moves) | minmod | superbee (second order, slope-limited: the share follows
    # where in the class the stems sit, from the neighbours; less spread from the arithmetic)
    bin_order: str = "first"
    # dbh classes only. share: a share of each class moves to the next, at the class centre's dbh | mean: each class
    # keeps its stems' quadratic-mean dbh and grows at it, and moves whole to the class holding its new mean, merging
    # there (geometric edges, narrow at the small end; an entry splits into ENTRY_SIZES sizes at sapling_dbh_sd)
    bin_move: str = "share"
    bin_top: str = "shared"  # mean classes' top: shared (d_top) | d_max (each taxon's own, geometric from the recruits)
    # individuals only. 0: one stem per slot | k: each slot is a cohort with a stem count; an entry places k cohorts
    # per taxon at the quantile means of sapling_dbh_sd (one under a floor darker than ENTRY_OPEN_FLOOR); deaths take
    # stems from a cohort; when slots run short, cohorts of one taxon and one suppression state merge, nearest in
    # relative dbh and least leaf area first
    cohort_sizes: int = 0
    # what classes divide: height (h_top) | dbh (d_top, cm; each class carries its stems' mean height)
    bin_axis: str = "dbh"
    d_top: float = 200.0
    h_top: float = 46.0
    slots: int = 256
    substeps: int = 1  # Euler substeps for individuals' growth
    combine: str = "square_root"
    drivers: str = "degree_day_soil_water"
    drought_scale: str = "forclim"  # drought threshold: forclim (alpha_min = 1 - kdrtol) | lpjguess (alpha_min trait)
    drought_index: str = "forclim"  # forclim (one-layer bucket, annual AET/PET) | annual_supply | supply_pet (v0.3)
    est_gate: str = "index"  # establishment drought gate on: index | top_fraction (LPJ-GUESS awcont)
    # gate: ForClim's sqrt(1 - dr), dr = (1 - index) / (1 - alpha_min), nil from dr = 1, and establishment only where
    # index >= alpha_min; graded: growth and establishment 1 / (1 + (dr / 0.75)^4), a Hill curve as in 3-PG's soil-water
    # modifier, half where ForClim's is half, with a tail past the tolerance; its steepness is a prior;
    # graded_growth: the curve on growth, the gate on establishment; graded_est: the reverse
    entry_fit: str = "inside"  # shared room: est_ok on the offers, so the room refills (inside) | beside light, cutting what a kind wins (outside)
    drought_form: str = "gate"
    # drought_form "line": growth x (1 - b x shortage) by kind (rates.DROUGHT_LINE_SETS[drought_slopes]), needs combine square_root
    drought_end: str | None = None  # kind | hard: which slopes, every kind at the same end
    beech_cold: str | None = None  # None | gentle | steep: beech's seed falls below rates.BEECH_COLD_W0 by its end's share a 100 m of cooling (rates.BEECH_COLD)
    drought_slopes: str | None = None  # runs | sun | thornthwaite: the set fitted on the evaporation the run's drought index is worked on (rates.DROUGHT_LINE_SETS)
    drought_b: tuple = ()  # ((taxon, b), ...) in place of the slopes, for bench arms (birch at 0)
    drought_keep: tuple = ()  # kinds keeping today's limit, growth and entry, beside the line (alder's arm)
    drought_entry: str = "line"  # line: entry x (1 - b x shortage), no door | door: today's alpha_min door
    drought_young: float = 0.0  # yearly death of stems under SAPLING_D in a year as dry as rates.YOUNG_DRY_S (mortality "drought_young"); 0 | 0.10
    # low | high: the end of rates.ELM_DISEASE and rates.ASH_DIEBACK for mortality "elm_disease" and "ash_dieback"; for runs from
    # today on. None: neither disease, for runs of the past. Both present everywhere from the first year unless disease_arrival is set
    disease: str | None = None
    # First hazard year, local (row, column) cells, and near radius band for the enabled diseases.
    disease_arrival: tuple[int, tuple[tuple[int, int], ...], str] | None = None
    # ash's tolerance of dieback passed on by seed (rates.spared_line): (heritability of the hidden score, share spared at the start or
    # None for ASH_TOLERANT's, share of pollen from outside, share of seed from outside). Ash outside is unselected. None: not passed on
    ash_inherit: tuple[float, float | None, float, float] | None = None
    # forclim1994: Bugmann 1994's kDDMin (kddmin94) on his degree days (monthly sum above 5.5 C with the spread
    # correction); forclim1994_sum: Huber 2019's kddmin on that sum; forclim: kddmin on the plain monthly sum above
    # 5.5 C; lpjguess: gdd5min_est on the plain sum above 5 C
    gdd_scale: str = "forclim1994"
    mortality: tuple[str, ...] = ("background_max_age", "slow_growth_forclim", "cold_dieback", "flood_stress")
    stress_capped: str = "exempt"  # trees past the dbh cap and the 0.03 cm/yr test: exempt | apply
    # soil nitrogen: none | forclim1994 (rates.f_nitrogen on the ground's n_avail, a fourth factor beside degree
    # days, drought and wetness, as bugmann1994ecology eq. 3.28)
    fertility: str = "none"
    # growth by soil food (rates.f_soil_food on the ground's soil_food per class, 0 very poor to 4 very rich, 5 carbonate): off
    # | esc (Bulletin 124 as printed) | measured (its cells for lime, oak and beech on poor ground replaced)
    soil_food: str = "off"
    soil_food_under: float = 0.29  # share of growth where the guide puts a kind under its middle third: 0 to 0.57, the middle of 0-0.5 over 0.875
    soil_food_lent: tuple = ()  # ((kind, kind whose row it takes), ...): a guess for a kind with no row of its own, by name
    # Very Poor ground (bog peat by base status): off | growth (ESC yield ratio) | entry (Zehetmayr) | both
    esc_floor: bool = True  # under esc_climate: unsuitable's middle a floor, or (False) the last slope on to 0, slow-growth deaths thinning
    esc_climate: bool = False
    exposure_height: bool = False  # tallest height by exposure: h_max x (the ground's gyc_share, Worrell's GYC over its zone's) ^ the kind's height-by-yield-class power; trees at it stop thickening  # growth by ESC's warmth (AT5, the ground's gdd5) and windiness (DAMS, the ground's "dams") classes, worst of the two (rates.ESC_WARM, ESC_WIND)
    very_poor: str = "entry"
    est_light: str = "kly94"  # floor light for entry: kly94 (ForClim class) | score (rates.score_bar on shade_score)
    poor_peat_entry: tuple = ()  # ((taxon, share), ...) in place of the library's poor_peat_entry
    very_poor_unsuitable: float = 0.25  # ESC yield ratio for unsuitable taxa: under 0.5; low 0, middle 0.25, high 0.5
    n_avail: float = 100.0  # kg N/ha/yr where the ground gives none (bugmann1994ecology p. 102 assumed 100)
    # wet ground: weald (flood days slow growth and kill, FLOOD_FULL) | limits (rates.wet_stress: saturation from
    # water_depth and flood days against per-taxon limits; over 1 bars establishment, and with wet_adults kills) |
    # graded (rates.wet_room: the share of roots under water slows growth and establishment; no bars)
    # where the ground gives no water_depth, limits and graded read it as 99 m, no stem waterlogged (synthetic grounds give none)
    wet_rule: str = "limits"
    wet_depth: float = 0.3  # m: water within this depth counts as saturated; prior
    flood_entry: bool = False  # use flood_entry_min from standing-water trials for entry only
    flood_limits: str = "library"  # library (trait table as-is) | fnr_checked (rates.FLOOD_LIM_FNR_CHECKED from primary FNR 2021 check)
    wet_adults: bool = True
    wet_growth: str = "table"  # table: f_wet for all (default); sourced: a taxon's sat_growth at sat_lim saturated days replaces the wetness-table f_wet
    wet_seedlings: bool = True  # over the limit bars establishment
    # None | kind | hard: pine and birch by depth (rates.WET_SLOPE_*, no door; young thinned at entry, grown die only at the
    # surface); kinds without a count: hard keeps today's limits, kind takes pine's fed curve (a guess); alder keeps today's
    wet_slope: str | None = None  # hard_mean gives birch pine’s May–October window, hard_shared also gives it pine’s entry curve; planted uses separate planting trial curves
    wet_slope_guess: float | None = None  # GUESS: under wet_slope, pine's and birch's f_wet input (inside the square root in forclim-like) with water at 0.1-0.3 m (0 m at most this); orch's ends 0.1 and 0.3
    wet_slope_guess_fed: float | None = None  # GUESS: the same on ground that is not very poor (over rates.VERY_POOR_BASE; bog is under), such as wet floodplain; None: wet_slope_guess there too
    young_slow_with_shade: bool = False  # slow_young beside shade_young counts overtopped deaths twice: refused unless this says so
    slow_mean: bool = False  # stems from SAPLING_D up to the table's (or every size without it) count slow by their five-year mean growth under SLOW_DD, not three slow years running
    young_slow: str | None = None  # None | kind | hard: stems under rates.SAPLING_D die by their five-year mean growth (mortality "slow_young"), not the three-year count
    growth_mean: int = 0  # growth_table and growth_size read 0: this year's diameter growth | N: each tree's running mean, weights 1/min(years, N), as counted between visits
    wet_winter: float = rates.WET_WINTER  # graded: weight of a dormant month's drowned roots
    wet_death: bool = False  # graded: yearly hazard WET_HAZARD x the growth lost to drowned roots
    wet_combine: str = "inside"  # f_wet inside the combine rule | outside it, multiplying growth in full
    wet_ramp: str = "months"  # adult hazard reaches WET_HAZARD WET_RAMP_DAYS past the limit (months), when wet all season (season), or at twice the limit (double)
    wet_years: int = 1  # consecutive years over the wet/flood limit before adult flood_hazard applies (limits only; 1 = immediate, default)
    # trial_entry raises direct saturation limits for entry only where seedlings survived standing water.
    wet_days: str = "direct"  # saturated days a taxon stands: its sat_lim where seen over repeated seasons, else the wl_tol score (direct); any sourced sat_lim, one-season tests too (direct_any); the score alone (score; unsourced, Frye 1992 has 18/19 oaks through 120 d); at least flood_lim (score_or_flood); or repeated-season sat_lim and at least flood_lim (direct_or_flood)
    stress_as: str = "probability"  # ForClim's 0.368: probability (hazard 0.459) | hazard (0.368 used as a hazard)
    # yearly death chance after SLOW_YEARS slow years: rates.STRESS_P_MEASURED (beech's measured excess, borrowed by
    # every taxon) | None: ForClim's STRESS_P 0.368, read through stress_as
    stress_p: float | None = rates.STRESS_P_MEASURED
    crowns_measured: bool = False  # adult crown areas from rates.CROWNS_MEASURED
    oak_measured: bool = False  # oak's light minimum, acorn crop and jay distance from rates.OAK_MEASURED
    yew_measured: bool = True  # yew's female share, first seed and peak growth from rates.YEW_MEASURED
    browse_h: float = rates.BROWSE_H  # m: browsers' reach when the ground sends no browse_h
    stress_p_sapling: float | None = rates.STRESS_P_SAPLING  # stress_p for stems under rates.SAPLING_D: rates.STRESS_P_SAPLING | None: as the rest
    disturbance_interval: float | None = 300.0  # ForClim shifting mosaic (huber2019projections ch. 3 p. 145)
    reset_besides_wind: float | None = None  # storm+reset: years between whole-stand clearings by all but wind; must be named
    reset_spares_below: float = 0.0  # m: a reset leaves stems shorter than this standing (as windthrow does); 0 kills all
    pine_local: tuple[float, float] | None = None  # prior (short 2Dt scale in m, share), rest at disp_m
    dispersal: str = "none"  # none | two_dt | exponential | gaussian
    edges: str = "closed"  # closed | wrapped
    support_m: float = 150.0
    disperse_method: str = "shift"  # shift (fixed offset order) | fft (same sum by FFT; for a wide kernel)
    # birds carry and bury a share of nuts in one hop (spatial.BIRD_HOPS): off | low | high (shares guessed, spatial.BIRD_SHARE);
    # jays for oak, hazel and beech, rooks for oak onto open ground (by floor light); the nutcracker for hazel only by name.
    # Rooks take their share first and jays theirs of the rest: with both, high is 10 % rooks, 9 % jays, 81 % local for oak
    bird_carry: str = "off"
    # This switch affects the local kernel only. National far seed has its own travel rules.
    jay_beech: bool = True  # turn off to leave beech on its local kernel while jays carry acorns
    nutcracker: bool = False
    rook_oak: bool = True  # turn off to isolate jays under bird_carry
    rook_hazel: bool = False  # assumed, no source: rooks bury hazelnuts as they do acorns, same share and reach
    # Where birds cache carried nuts within their hop ring (local kernel only):
    # uniform (default: jays uniform in K, rooks scaled by floor so shaded landings are lost);
    # light | open: jays (and rooks when on) direct in-domain carried seed to reachable land stands in proportion
    # to floor light (light) or floor light squared (open), conserving in-domain carried seed.
    bird_target: str = "uniform"
    seed_rain: float = 0.0  # seeds per m2 per year for every taxon
    seed_rain_years: int | None = None  # rain stops at this year; None: never
    est_cap: float = rates.EST_CAP  # 0 shuts establishment under every rule
    soil: str = "supplied"
    water: str = "supplied"
    soil_start: float = 0.0  # tracked soil maturity at the start, yr
    off: frozenset = field(default_factory=frozenset)
    # What clears stands: reset (disturbance_interval) | none | fire (fields burned, fire_intensity) | storm | storm+fire |
    # storm+reset (gales, and reset_besides_wind for what is not wind, so wind is not counted twice)
    disturbance: str = "reset"
    fire_curve: str = "ryan1988"  # fire death logistic: ryan1988 (rates.RR, bark capped where it turns up) | ryan_amman1994 (rates.RA, the authors' saturating revision)
    melt: str = "forclim"  # snowmelt in weald's own bucket: forclim | degree_days (Kuusisto 1980, water.thaw)
    forclim_draw: str = "stabilize"  # ForClim bucket draw rule when tracked: forclim | stabilize | full_access (water.DRAW_RULES)
    # gales: sd of one shift on log(moment/anchorage) shared by a stand's stems, the tree-to-tree spread shrunk to keep
    # GALES_SIGMA in all. Zero leaves all variation between individual trees.
    storm_spread: float = 0.0
    # quine uses a height ramp, lift the Carron step, gales the ForestGALES moment and Nicoll anchorage.
    # gales_interior uses the interior peak, gales_pulse a fitted gust duration.
    # gales_edge fits advancing gaps to 1987 and Carron, with Finnish pine pulls and first damage.
    # gales_roots adds conifer sway and first damage for pine. Like gales_pulse it counts sway twice.
    # gales_winter and gales_pulse_winter assume bare deciduous crowns at each annual peak.
    storm_rule: str = "gales"  # no ground gley where the ground gives no gleyed share
    storm_adapt: float = 0.0  # storms: the start gust rises as (gust_50 / STORM_REF50)^storm_adapt; 0 is a fixed 30 m/s
    # Leaf area that shades: weald (a_adult crowns, LAI_CROWN, k from cast) | pretzsch_l1 | pretzsch_l2 (crown projection
    # from Pretzsch 2014, Huber 2019 Table S4) | forclim1994 (Bugmann 1994: mean foliage curve, double-sided area
    # spread over the patch, kLAtt) | forclim2009 (Didion et al. 2009: dynamic foliage and its growth feedback)
    canopy: str = "forclim1994"
    light_curve: str = "forclim1994"  # growth's light response: weald (lc) | forclim1994 (eqs. 3.22-3.24 by kla94) | saturating (rates.K_LIGHT)
    k_light: str = "fit"  # saturating: fit | low | high | rows_low | rows_high (rates.k_light_of)
    # young trees' light (rates.YOUNG_*): forclim, as grown trees | counted: enter above the darkest living light at 1.3 m,
    # grow by the saturating curve, pay the light budget as s**L, are slow by growth with the light part out, and die of
    # shade by young_shade_p (mortality "shade_young"); faded to the grown rule between rates.YOUNG_D
    young_light: str = "forclim"
    young_k: str = "today"  # today: k_light as given | low: elm and ash by their counted height growth at lowest light
    young_lent: str = "with_ash"  # with_ash | without_ash: the line uncounted kinds are read on
    young_hazel_l0: float | None = None  # hazel's darkest living light, no count: name an end, 0.008 or 0.026
    crowns: str = "today"  # today (a guessed grown crown, trunk to the 1.5) | counted | crowded: each kind on its own counted line (rates.CROWN_COUNTED), hazel by its stool
    crown_hazel_cm2: float = 19.0  # hazel's trunk at 1.3 m a m2 of crown under counted crowns: 19, ends 11 and 27
    # own (44 trees, nearly all one place: no line for Scotland, and gave crown cover 2.5-3 in mixed boxes) | lime: elm's line under
    # counted crowns, the boxes' (orch 56c19b3d)
    crown_elm: str = "own"
    crown_ash: str = "own"  # own (387 trees, nearly all one place) | hemery: ash's line under counted crowns
    young_hazel_seed: float | None = None  # hazel from seed at 0.8 m (librarian hazel-two-counts-1.md: about 0.10, 0.05-0.15); the grown bush keeps young_hazel_l0 from 2 m
    young_p0: float = 0.30  # chance a year of dying of shade at the darkest living light
    young_m: float = 3.0  # light, over the darkest living, at which that chance reaches nought
    # (young_p0, young_m) for the light-demanders, LPJ-GUESS's shade-intolerant class (est_max 0.2: birch, willow, juniper,
    # aspen); young_p0 and young_m then hold for the rest. A class rule: the shade-bearers' pair rests on one elm count
    young_shade_light: tuple[float, float] | None = None
    k_light_over: tuple = ()  # (taxon, k) pairs replacing the k rates.k_light_of gives
    # individuals, off at 0: light is uneven inside a stand. Each tree keeps a spot, and gets exp(-(L^-c - 1) G) where its stand has
    # L at its height, G gamma of shape 1/c and mean 1/c over the spots, so the spots' mean is L and open ground stays even
    # (rates.spot_light). Entry passes the door spot by spot. The spot fades toward another with correlation light_spots_keep a year
    light_spots: float = 0.0
    light_spots_keep: float = rates.SPOT_KEEP
    side_light: str = "none"  # none | swap: stands swap light with those of the eight cells round theirs, layer by layer (rates.swap_light)
    side_b: float = rates.SIDE_B  # metres sideways per metre down
    side_ground: float = rates.SIDE_GROUND  # weight of the swap between treeless ground and the rest; 1: as among wooded cells
    growth_budget: str = "off"  # off | light: height growth held within each tree's share of its stand's caught light (rates.light_budget)
    light_even: bool = False  # growth_budget light with no rsds in the forcing: rates.RSDS everywhere, named, or refused
    # off | forrester2017: kinds whose leaf by stem is off measured take it (rates.leaf_stem_mends) | forrester2017_stand: pine alone
    # uses stand trunk area | forrester2017_density: pine alone uses stems per hectare
    leaf_stem: str = "off"
    # Optional diameter (cm) below which stems count in proportion to trunk area in the density equation.
    leaf_density_full_cm: float = 0.0
    leaf_crown: tuple = ()  # (taxon, m2 of leaf a kg) pairs: these are stools, leaf read from crown (rates.leaf_area)
    shade_death: str = "pooled"  # shade_light's curve: pooled (one for all) | kin (rates.death_kin)
    # counted (young_shade_p on the counted darkest living light) | petritan (SHADE_CURVES' fitted hazard at the crown) |
    # measured (rates.YOUNG_DEATH_MEASURED: ash, beech and oak each from its own source, every other kind counted).
    # Young stems only, faded by young_weight as the counted rule is. petritan needs shade_death="kin"
    young_shade: str = "counted"
    young_beech: str = "high"  # young_shade measured: beech's two ends, low kunstler2005 (2 % a year at 5 % light) | high petritan2007 (12 %)
    # weald (shared cap, then filters) | forclim1994 (per taxon, kLy floor threshold, seed never limiting) |
    # forclim1994_seeded (forclim1994 times weald's seed saturation 1 - exp(-seed / SEED_HALF))
    # establishment: forclim1994_seeded | forclim1994 | weald | huber2019_shared (one total per stand, kTrMax,
    # shared among the taxa that pass; huber2019projections ch. 3 option E3) | huber2019_seeded (shares and total
    # by weald's seed term)
    establishment: str = "forclim1994_seeded"
    # counted_seed: est_max (1 - exp(-seed / half)) x light, half = est_max x the seeds needed for one young tree; no shared cap
    seeds_end: str | None = None  # counted_seed: low | high end of rates.SEEDS_PER_TREE_RANGE (elm, lime), under seeds_per_tree
    seeds_per_tree: tuple = ()  # ((taxon, seeds fallen for one young tree of 1.3 m in the open), ...); overrides rates.SEEDS_PER_TREE. Not the age at first seed
    # counted_young: one number a kind, young trees of 1.3 m a year per m2 of ripe crown in the open, from its own seed;
    # seed is still carried for spread. ((taxon, young_m2), ...); kinds not given take counted crop / seeds_per_tree
    young_m2: tuple = ()
    # counted_young: kinds not in young_m2 take rates.YOUNG_BY_SEED's low | high end (pine, birch, oak, hazel, beech counted;
    # the rest borrow the nearest in seed size, rates.YOUNG_BY_SEED_AS, a guess)
    young_end: str | None = None  # middle: every kind at one ruler's middle, rates.YOUNG_MIDDLE
    # boxes, provisional (orch 15176e05, until a kept field set judges it): counted_young, entry_cap none, count_once, both young_ends run
    entry_cap: str = "est_max"  # counted_young: est_max (est_max (1 - exp(-seed / half))) | none (seed landed x young_m2 over the crop; room is light and crowding)
    # counted_young: the counts of young at 1.3 m in grass hold their deaths, waiting and turf, so ground plants act as their est
    # over entry_ground_ref (the est of the grassland counted). True: seedling stage loses only killed; "extra": charges
    # SEEDLING_DEATH * (1 - pace) for years beyond the open pace (0 at pace = 1, plus seedling_killed); "standing": the stage
    # also holds the young that will die on the way. Entry is the count over the share living to H0 at the open pace, and every
    # seedling faces SEEDLING_DEATH each year, so arrivals at the open pace are still the count.
    # "pine_four" instead restores four annual losses for pine alone (mar_four, building).
    count_once: bool | str = False
    seedling_death: float | None = None  # a year, in place of rates.SEEDLING_DEATH; read under seedling_stage unless count_once is True
    entry_ground_ref: float | str | None = None  # a share, or "counted" (rates.ENTRY_GROUND_REF a kind)
    young_oak: str | None = None  # counted | by_seeds | bench_high | old_low | old_middle | old_high: oak's young a m2 of crown by name (rates.YOUNG_OAK_ENDS), in place of young_m2's
    # counted entry: young a m2 of ground a year for all kinds together, shared by what each offers (young_m2 x crown x light);
    # None: each kind fills est_max by itself
    entry_room: float | None = None
    crops: tuple = ()  # ((taxon, seeds a m2 of ripe crown a year), ...): replaces the crop (after counted_crop), for spread and entry alike
    # sd of normal noise on a new sapling's dbh, cm, individuals in diameter growth only (huber2019projections ch. 3
    # App. S1 p. 180 kInitDBHsd 0.1, for vertical structure in monospecific stands); 0 plants identical saplings
    sapling_dbh_sd: float = 0.0
    # individuals: each tree's growth times exp(vigour_sd v - vigour_sd^2 / 2), v a standard normal drawn at entry that moves each year with
    # correlation vigour_keep, so the fast stay fast and it fades (tree-to-tree-1.md: 0.7 over ten years). 0: all trees of a size grow alike
    vigour_sd: float = 0.0
    vigour_keep: float = 0.965  # 0.7 over ten years
    # individuals: each stand's trees stand on a patch of this many m2 that speaks for the stand's ground (seed out and all
    # observed times ground over patch); off, the stand is its ground and must hold at most SLOT_M2 m2 a slot
    patch_m2: float | None = None
    # individuals, whole: a kind expecting under young_lump young on a patch in a year gets one with chance e / young_lump,
    # counting young_lump trees, so the year a rare kind takes hold rests on many small draws, not one
    young_lump: float | None = None
    observe_due: bool = False  # raw "due": young expected before the draw (its last bits differ between compact and dense)
    observe_entry: bool = False  # raw ENTRY columns, counted entry link by link
    # single trees: per-tree storm work done on a pool of the live slots alone, sized to this share of all slots
    # (the whole grid as before in any year with more live); None: on every slot
    live_pool: float | None = None
    # single trees: start a run with fewer slots and double on any chunk where a stand hits the cap, up to slots
    fit_slots: bool = False
    # establishment also needs the coldest month at or below tcmax_est (ForClim kWiTX, Huber 2019 ch. 4 Table S1.1)
    warm_limit: bool = False
    observe: str = "stand"  # stand | row | domain
    tiles: tuple[int, int] | None = None
    dtype: str = "float64"  # float64 | float32 (the runner builds and steps the model with 64-bit off)
    # average: the ground's climate is the long-run mean year, and every limit reads it. yearly: the ground gives
    # each year's weather; limits defined on long-run means (LPJ-GUESS tcmin_est and tcmin_surv: 20-yr mean of the
    # coldest month) read a running mean, the others read the year.
    climate: str = "average"
    # under climate="yearly", lime's tw_seed (fitted on average years) reads: average (20-yr running mean of the
    # warmest month) | year. pigott: the year's chance of fertilisation from the ground's tx_flower (rates.LIME_P)
    seed_warmth: str = "average"
    # individuals' diameter: allometric (dbh from height, frozen past X_MAX) | past_cap (past X_MAX it keeps growing at
    # the cap rate times R) | fish2010 | adams2009 (pine's increment prescribed by size; diagnostics). Not allometric: d0 carried
    dbh_growth: str = "allometric"
    growth_state: str = "diameter"  # height | diameter (individuals: ForClim's dbh increment; dH = f_h dD)
    allometry: str = "light"  # diameter: light (gS from light at the tree) | taxon (kSMin) | fixed (ALLOM_S)
    # diameter: kg (Huber's diameter increment, height following) | top_height (height from the yield tables' top height
    # by age at R, diameter following through the light-dependent slope gS, capped near h_max by TOP_HEIGHT_CAP)
    seedling_end: str = "hill"  # under seedling_stage: hill (rates.SEEDLING_YEARS_HILL: Kirkton and Iceland, Kirkton had sheep inside some years, so perhaps too slow; pine may lead by its source: Hagglund's curve against birch's two field figures, no pine beside birch on one hill) | lowland (rates.SEEDLING_YEARS); no judge for either
    seedling_pace: str | None = None  # under seedling_stage, pine's pace by height (rates.SEEDLING_PACE_PINE, Rao 2017): None (even) | hold | open
    seedling_stage: bool = False  # kinds in rates.SEEDLING_YEARS enter as seedlings in 0.1 m classes and grow to H0 year by year (R with light out, times the seedling shade curve, times 1 - the ground's seedling_bitten); state sdl (..., C, T, S) stems a stand
    seedling_flood: str = "none"  # under seedling_stage and wet_rule limits: none (sdl ignores floods/saturation, default) | hazard (annual flood/saturation hazard exp(-WET_HAZARD * beyond), immediate even if wet_years > 1) | gate (annual wet/flood entry gate multiplies sdl)
    seedling_wet: str | None = None  # under seedling_stage: pine's and birch's height growth to H0 by water depth (rates.SEEDLING_WET, measured) in place of f_wet, which stays for trees: None (f_wet) | birch (only birch on the paired curve) | pine (only pine, birch keeps f_wet) | hard (birch on pine's curve) | kind (birch by its own field trial) | paired (the same, its share at the surface fitted to birch and pine planted side by side) | steady (pine on constant water, birch as paired) | sown (pine on scalped peat, birch as paired) | sown_pine (same pine, birch keeps f_wet)
    split_follow: bool = False  # with height_growth split: a stem's diameter growth no more than its height growth over Huber's light allometry f_h (more height per cm in shade)
    split_room: bool = False  # with height_growth split: height growth the yield table's pace times the stand's stems a ha over rates.ROOM_STEMS (to 1) plus the open-grown curve's (rates.h_open at the new diameter) times the rest, so a tree with room is shorter and thicker
    crowd_diameter: bool = False  # diameter growth of every stem, leaders too, times min(1, crown cover of its stand ^ -rates.CROWD_K); height untouched
    open_pace: bool = False  # with height_growth split: diameter pace from White 1998's open-grown ring widths (rates.WHITE_OPEN), the rest at oak's share of Huber's (a guess)
    height_growth: str = "kg"  # kg | top_height (diameter led by the yield table's top height) | split (individuals: height on the table's top-height curve, diameter at Huber's peak by height group, each its own pace; d0 holds the difference)
    resprout: str = "none"  # none | stump: dying stems in a taxon's sprouting sizes come back as recruits (rates.SPROUT_STUMPS)
    # smallest sprouting size: age (open-grown diameter at the source's youngest age) | recruit (any recruit)
    sprout_from: str = "recruit"  # recruit: any stem from D_REC sprouts (no lower limit found: johansson1992 birch of 1.6 cm, oak seedlings) | age: from the open-grown width at the youngest age
    sprout_taxa: tuple[str, ...] = ()  # taxa that sprout, of the table's; () all of them
    top_kill: str = "off"  # off | split | all (upper bound), for annual fire and storm fields with stump sprouting
    sprout_rates: tuple = ()  # ((taxon, recruits_per_stump), ...): replace the rate and diameter curve for listed taxa (needs resprout="stump")
    observe_light: bool = False  # RAW's lit, floor and gap: a second light pass each year
    sprout_table: str = "stumps"  # stumps: rates.SPROUT_STUMPS and SPROUT_BY_D, measured on cut stumps | 2015: rates.SPROUT
    stool_size: bool = False  # diameter growth stops at STOOL_D for the multi-stemmed taxa listed there
    stool_life: str | None = None  # None | low | middle | high (rates.STOOL_LIFE): a hazel past rates.STOOL_LIFE_D is a bush that sheds stems in shade and keeps itself by new shoots; it dies whole of age, of ground too poor or dry to grow on, and of light under its darkest
    stool_keep: bool = False  # a stem of a STOOL_D taxon killed by slowness leaves its stool, which sprouts (needs resprout="stump")
    hazel_seed_lag: float = 3.0  # top_height: seasons hazel from seed trails the coppice regrowth its curve is fitted to
    kg_rule: str = "g1"  # diameter: g1 (Huber's peak increment by h_max) | canopy (matches canopy_yr) | g1_listed
    h_max_set: str = "library"  # library | huber2019 (Table S1 kHMax1 where the taxon is listed)
    kla_source: str = "shade_tol"  # diameter: light class 9 - 8 shade_tol | treepars2 (kligha)
    mortality_size: bool = True  # background 0.1 (dbh / d_max)^2.3 (huber2019projections App. S1 eq. 10); False: ln(100) / max_age (ForClim, age-mortality preset)
    # with mortality_size: size (d_max as it stands) | size_plus_age (plus ForClim's ln(100) / max_age) | size_at_age
    # (d_max replaced by the diameter each taxon reaches at max_age growing open, in full light, at R = 1)
    mortality_form: str = "size"
    # lc: the library's (source) | niinemets_rank (the library's own lc values reassigned by shade_tol rank, most tolerant
    # lowest; tied ranks share their mean)
    lc_rule: str = "source"
    compact: bool = True  # step only stands that can hold trees, for whole stems, in chunks whose fractions hold
    # ground plants per stand, stepped monthly: off | simple (processes/ground_layer.py; kinds from ground_kinds)
    ground_layer: str = "off"
    ground_kinds: str = "ground4"
    # deer browsing from a held herd (processes/browse.py, wights' rule): off | low | middle | high; the forcing gives deer
    # (per km2 of land, per cell) and may give grass_round (open grass over the 5 km round; else the cell's own)
    browse: str = "off"
    browse_choice: str = "scottish"  # browse.SCOTTISH | HAINICH
    # where the ground layer holds bramble: unseen (trees browsed as if it stood not there: the high end of what trees lose)
    # | counted (browse.counted, then split over trees and bramble, its share taken off its live mass: the low end)
    browse_bramble: str = "unseen"
    # none | half | full: each stand's bite cut by its bramble cover (forcing bramble_cover, 0-1) times 0, 0.5, 1, the bites
    # spared moved to the cell's open stands by offer, so the cell's share eaten stands; assumed, no count (browse.SHELTER)
    browse_shelter: str = "none"
    ground_fields: tuple = ("live", "dead", "cover", "height")  # kept by month for the last year (ground_layer.FIELDS)
    # year: the tree year steps the ground under its own floor light | months: the caller steps it by ground_month
    # (runner.ground_month) under last year's floor light, and the tree year reads the establishment factor they left
    ground_step: str = "year"
    dead_wood: bool = False  # retain dead stems by kind, diameter and state

    def __post_init__(self):
        if not 0 <= self.storm_spread < rates.GALES_SIGMA:
            raise ValueError(f"storm_spread must be non-negative and below GALES_SIGMA ({rates.GALES_SIGMA}) "
                             f"to leave variation between trees, got {self.storm_spread}")

    @property
    def gales(self):
        return self.storm_rule in ("gales", "gales_edge", "gales_winter", "gales_interior", "gales_roots", "gales_pulse", "gales_pulse_winter")


SLOT_M2 = 4.0  # most ground a single-tree slot may stand for, m2: a young wood holds thousands of stems a ha


def _normal(u):
    """Standard normal from uniform u, finite in float32 too (1 - 1e-12 rounds to 1 there)."""
    e = jnp.finfo(u.dtype).eps
    return jax.scipy.special.ndtri(jnp.clip(u, e, 1 - e))

class Model:
    def __init__(
        self,
        cfg: Config,
        traits: dict[str, np.ndarray],
        cell_m: float,
        taxa: list[str],
        classes: tuple[SiteClass, ...] = DEFAULT_CLASSES,
    ):
        if cfg.representation not in ("bins", "individuals"):
            raise ValueError(f"representation {cfg.representation!r} is not built in v0")
        if cfg.young_lump is not None and not (cfg.representation == "individuals" and cfg.number == "whole" and not cfg.cohort_sizes and 0 < cfg.young_lump <= 1):
            raise ValueError("young_lump needs individuals, number whole, no cohort_sizes, and 0 < young_lump <= 1")
        if cfg.vigour_sd > 0 and (cfg.representation != "individuals" or cfg.cohort_sizes or cfg.growth_state != "diameter"):
            raise ValueError("vigour needs single trees (individuals, no cohort_sizes) growing in diameter")
        if cfg.patch_m2 is not None and (cfg.representation != "individuals" or not 0 < cfg.patch_m2 <= SLOT_M2 * cfg.slots):
            raise ValueError(f"patch_m2: single trees only, up to {SLOT_M2} m2 a slot")
        if cfg.number == "expected" and cfg.representation == "individuals":
            raise ValueError("individuals run whole stems only in v0")
        if cfg.stress_as not in rates.STRESS_AS:
            raise ValueError(f"stress_as must be one of {rates.STRESS_AS}")
        if (cfg.growth_state not in ("height", "diameter") or cfg.kg_rule not in rates.KG_RULES
                or cfg.allometry not in rates.ALLOMETRIES or cfg.kla_source not in ("shade_tol", "treepars2")):
            raise ValueError("growth_state height|diameter; kg_rule, allometry, kla_source from rates")
        if cfg.bin_flux not in ("centre", "face"):
            raise ValueError("bin_flux: centre | face")
        if cfg.bin_top not in ("shared", "d_max") or (cfg.bin_top == "d_max" and cfg.bin_move != "mean"):
            raise ValueError("bin_top: shared | d_max (d_max needs bin_move='mean')")
        if cfg.bin_move not in ("share", "mean") or (cfg.bin_move == "mean" and cfg.bin_axis != "dbh"):
            raise ValueError("bin_move: share | mean (mean needs dbh classes)")
        if cfg.bin_order not in ("first", "minmod", "superbee"):
            raise ValueError("bin_order: first | minmod | superbee")
        if cfg.canopy not in rates.CANOPIES:
            raise ValueError(f"canopy from {rates.CANOPIES}")
        if cfg.light_curve not in ("weald", "forclim1994", "saturating"):
            raise ValueError("light_curve: weald | forclim1994 | saturating")
        if cfg.establishment not in ("weald", "forclim1994", "forclim1994_seeded", "huber2019_shared", "huber2019_seeded", "counted_seed", "counted_young"):
            raise ValueError("establishment: weald | forclim1994 | forclim1994_seeded | huber2019_shared | huber2019_seeded | counted_seed | counted_young")
        if cfg.entry_room is not None and (cfg.establishment not in ("counted_seed", "counted_young") or cfg.entry_room <= 0):
            raise ValueError("entry_room: a positive number, with counted_seed or counted_young")
        if not (isinstance(cfg.count_once, bool) or cfg.count_once in ("extra", "standing", "pine_four")):
            raise ValueError(f"count_once: False, True, 'extra', 'standing' or 'pine_four', not {cfg.count_once!r}")
        if cfg.count_once in ("extra", "standing", "pine_four") and not cfg.seedling_stage:
            raise ValueError(f"count_once={cfg.count_once!r} charges deaths in the seedling stage: it needs seedling_stage=True")
        if cfg.seedling_death is not None and (not cfg.seedling_stage or cfg.count_once is True or not 0 <= cfg.seedling_death < 1):
            raise ValueError("seedling_death: a share a year in [0, 1), under seedling_stage and a count_once that charges deaths")
        if (cfg.young_end is not None or cfg.entry_cap != "est_max" or cfg.count_once is not False) and cfg.establishment != "counted_young":
            raise ValueError("young_end, entry_cap and count_once belong to establishment counted_young")
        if cfg.young_end not in (None, "low", "middle", "high") or cfg.entry_cap not in ("est_max", "none"):
            raise ValueError("young_end: low | middle | high; entry_cap: est_max | none")
        if cfg.entry_ground_ref is not None and not (cfg.count_once and (cfg.entry_ground_ref == "counted" or (not isinstance(cfg.entry_ground_ref, str) and cfg.entry_ground_ref > 0))):
            raise ValueError("entry_ground_ref: a positive est or 'counted', under count_once")
        if cfg.young_m2 and cfg.establishment != "counted_young":
            raise ValueError("young_m2 needs establishment='counted_young'")
        if cfg.disturbance == "storm+reset" and not cfg.reset_besides_wind:
            raise ValueError("storm+reset needs reset_besides_wind, the years between clearings by all but wind, by name")
        if cfg.disturbance not in rates.DISTURBANCES:
            raise ValueError(f"disturbance from {rates.DISTURBANCES}")
        if cfg.fire_curve not in rates.FIRE_CURVES:
            raise ValueError(f"fire_curve from {rates.FIRE_CURVES}")
        if cfg.ground_layer not in ("off", "simple"):
            raise ValueError("ground_layer: off | simple")
        if cfg.ground_layer != "off" and cfg.drivers != "degree_day_soil_water":
            raise ValueError("the ground layer reads drivers degree_day_soil_water")
        if cfg.bin_axis not in ("height", "dbh"):
            raise ValueError("bin_axis: height | dbh")
        self.dbh_bins = cfg.representation == "bins" and cfg.bin_axis == "dbh"
        self.mean_bins = False
        self.fixed_h = cfg.representation == "bins" and not self.dbh_bins
        if self.dbh_bins != (cfg.representation == "bins" and cfg.growth_state == "diameter"):
            raise ValueError("bins grow by diameter on diameter classes only: growth_state diameter with bin_axis dbh")
        if cfg.growth_state == "diameter" and cfg.dbh_growth != "allometric":
            raise ValueError("growth_state diameter needs dbh_growth allometric")
        if cfg.dbh_growth not in rates.DBH_GROWTH:
            raise ValueError(f"dbh_growth must be one of {rates.DBH_GROWTH}")
        if cfg.dbh_growth != "allometric" and cfg.representation == "bins":
            raise ValueError("dbh_growth other than allometric needs individuals")
        if cfg.dbh_growth in ("fish2010", "adams2009") and "pine" not in taxa:
            raise ValueError(f"dbh_growth {cfg.dbh_growth} prescribes pine's increment; the library has no pine")
        self.pine = list(taxa).index("pine") if "pine" in taxa else -1
        self.cfg = cfg
        self.taxa = list(taxa)
        if cfg.dead_wood:
            self.wood_losses = rates.wood_losses(self.taxa)
        self.T = len(taxa)
        self.classes = tuple(classes)
        self.C = len(self.classes)
        self.cell_m = cell_m
        self.cell_area = cell_m * cell_m
        if cfg.representation == "individuals" and not cfg.cohort_sizes and cfg.est_cap > 0 and cfg.patch_m2 is None and self.cell_area > SLOT_M2 * cfg.slots:
            raise ValueError(f"single trees on {cell_m:g} m cells hold under one tree in {self.cell_area / cfg.slots:.0f} m2: set patch_m2")
        if cfg.h_max_set not in ("library", "huber2019"):
            raise ValueError("h_max_set: library | huber2019")
        self.traits_in = dict(traits)
        s1 = [rates.HUBER_S1.get(t, (np.nan, np.nan)) for t in taxa]
        traits = dict(traits) | {"kg_peak": np.array([p for _, p in s1], float)}
        if cfg.crowns_measured:
            traits = dict(traits) | {"a_adult": np.array(traits["a_adult"], float)}
            for t, v in rates.CROWNS_MEASURED.items():
                if t in taxa:
                    traits["a_adult"][list(taxa).index(t)] = v
        if cfg.oak_measured and "oak" in taxa:
            i = list(taxa).index("oak")
            traits = {k: np.array(v, float) if k in rates.OAK_MEASURED else v for k, v in traits.items()}
            for k, v in rates.OAK_MEASURED.items():
                traits[k][i] = v
        if cfg.yew_measured and "yew" in taxa:
            i, m = list(taxa).index("yew"), rates.YEW_MEASURED
            traits = {k: np.array(v, float) if k in ("seed_m2", "maturity_yr") else v for k, v in traits.items()}
            traits["seed_m2"][i] *= m["female"]
            traits["maturity_yr"][i] = m["maturity_yr"]
            traits["kg_peak_obs"] = np.where(np.arange(len(taxa)) == i, m["kg_peak"], traits.get("kg_peak_obs", np.full(len(taxa), np.nan)))
        if cfg.forclim_draw not in water.DRAW_RULES:
            raise ValueError(f"unknown forclim_draw {cfg.forclim_draw!r}; choose from {water.DRAW_RULES}")
        if cfg.flood_limits not in ("library", "fnr_checked"):
            raise ValueError(f"unknown flood_limits: {cfg.flood_limits!r}")
        if cfg.flood_limits != "library" and cfg.wet_rule != "limits":
            raise ValueError("flood_limits needs wet_rule limits")
        if cfg.flood_limits == "fnr_checked":
            traits = dict(traits) | {"flood_lim": np.array(traits["flood_lim"], float)}
            for t, v in rates.FLOOD_LIM_FNR_CHECKED.items():
                if t in taxa:
                    traits["flood_lim"][list(taxa).index(t)] = v
        counted = cfg.establishment in ("counted_seed", "counted_young")
        if cfg.seeds_end not in (None, "low", "high") or (cfg.seeds_end and not counted):
            raise ValueError("seeds_end: low | high, with counted_seed or counted_young")
        if counted:
            traits = traits | {"seed_m2": rates.counted_crop(list(taxa), traits["seed_m2"])}
        if cfg.growth_mean and (cfg.cohort_sizes or not {"growth_table", "growth_size"} & set(cfg.mortality)):
            raise ValueError("growth_mean is the running mean of growth for growth_table or growth_size: no cohort_sizes")
        if {"growth_table", "growth_size"} <= set(cfg.mortality):
            raise ValueError("growth_table and growth_size are the same deaths counted two ways: give one")
        if cfg.entry_fit not in ("inside", "outside"):
            raise ValueError("entry_fit: inside | outside")
        if cfg.drought_form == "line":
            if cfg.combine != "square_root":
                raise ValueError("drought line: its factor is squared for the square-root combine; other combines would cost less")
            if cfg.drought_end not in ("kind", "hard") or cfg.drought_entry not in ("line", "door"):
                raise ValueError("drought line: drought_end kind | hard, drought_entry line | door")
            if cfg.drought_slopes not in rates.DROUGHT_LINE_SETS:
                raise ValueError(f"drought line: name the slopes' index, drought_slopes {sorted(rates.DROUGHT_LINE_SETS)}")
            if not cfg.drivers.startswith("degree_day"):
                raise ValueError("drought line: degree_day drivers only")
            if cfg.drought_entry == "line" and cfg.est_gate == "top_fraction":
                raise ValueError("drought line: entry reads the grown trees' shortage, not the top soil's; use drought_entry door with est_gate top_fraction")
        elif cfg.drought_end or cfg.drought_slopes or cfg.drought_b or cfg.drought_keep or cfg.drought_young:
            raise ValueError("drought_end, drought_b, drought_keep and drought_young belong to drought_form line")
        if (cfg.drought_young > 0) != ("drought_young" in cfg.mortality):
            raise ValueError("drought_young and mortality 'drought_young' go together")
        if cfg.disease_arrival is not None:
            start, cells, band = cfg.disease_arrival
            if not cfg.disease or not isinstance(start, int) or not 0 <= start < 2**32 or not cells or band not in rates.DISEASE_REACH:
                raise ValueError("disease_arrival needs disease, a nonnegative year, cells and slow | middle | fast")
            if cfg.tiles or cfg.representation != "individuals":
                raise ValueError("disease_arrival needs one untiled grid of individuals")
        if cfg.ash_inherit is not None:
            h2, spared, pollen, seed = cfg.ash_inherit
            if "ash_dieback" not in cfg.mortality or "ash" not in taxa:
                raise ValueError("ash_inherit needs ash and mortality ash_dieback")
            if not (0 <= h2 < 1 and (spared is None or 0 < spared < 1) and 0 <= pollen <= 1 and 0 <= seed <= 1):
                raise ValueError(f"ash_inherit: heritability under 1, a share spared between 0 and 1 or None, and two shares, not {cfg.ash_inherit!r}")
            if cfg.resprout != "none":
                raise ValueError("ash_inherit: a sprout is its stump's own tree, not a seedling; leave resprout off")
        if cfg.disease not in (None, *rates.ELM_DISEASE):
            raise ValueError(f"disease: None | {' | '.join(rates.ELM_DISEASE)}, not {cfg.disease!r}")
        if (cfg.disease is not None) != bool(set(rates.DISEASES) & set(cfg.mortality)):
            raise ValueError(f"disease and mortality {' or '.join(rates.DISEASES)} go together")
        if "ash_dieback" in cfg.mortality and (cfg.representation == "bins" or cfg.cohort_sizes):
            raise ValueError("ash_dieback spares the same tolerant trees each year: single trees, no cohort_sizes")
        if cfg.browse_shelter not in browse.SHELTER:
            raise ValueError(f"browse_shelter: none | half | full, not {cfg.browse_shelter!r}")
        if cfg.storm_adapt > 0 and cfg.gales:
            raise ValueError("storm_adapt moves the start gust of quine and lift; gales has no start gust, so it would do nothing")
        if cfg.young_slow not in (None, "kind", "hard"):
            raise ValueError(f"young_slow: None, kind or hard, not {cfg.young_slow!r}")
        if (cfg.young_slow is not None) != ("slow_young" in cfg.mortality):
            raise ValueError("young_slow and mortality 'slow_young' go together")
        if cfg.young_slow and "shade_young" in cfg.mortality and not cfg.young_slow_with_shade:
            raise ValueError("slow_young beside shade_young counts the overtopped twice; set young_slow_with_shade to run the pair")
        if cfg.slow_mean and (cfg.representation == "bins" or cfg.cohort_sizes):
            raise ValueError("slow_mean is each single tree's five-year mean: single trees, no cohort_sizes")
        if cfg.young_slow and (cfg.representation == "bins" or cfg.cohort_sizes):
            raise ValueError("young_slow is each single tree's five-year mean: single trees, no cohort_sizes")
        if cfg.wet_slope not in (None, "kind", "hard", "hard_mean", "hard_shared", "planted"):
            raise ValueError(f"wet_slope: None, kind, hard, hard_mean, hard_shared or planted, not {cfg.wet_slope!r}")
        if cfg.wet_slope_guess is not None and (cfg.wet_slope is None or not 0 < cfg.wet_slope_guess <= 1):
            raise ValueError("wet_slope_guess: a share in (0, 1], under wet_slope")
        if cfg.wet_slope_guess_fed is not None and (cfg.wet_slope_guess is None or not 0 < cfg.wet_slope_guess_fed <= 1):
            raise ValueError("wet_slope_guess_fed: a share in (0, 1], beside wet_slope_guess")
        if cfg.wet_days not in ("direct", "direct_any", "direct_or_flood", "trial_entry", "score", "score_or_flood"):
            raise ValueError(f"unknown wet_days: {cfg.wet_days!r}")
        if cfg.wet_days == "direct_or_flood" and cfg.wet_rule != "limits":
            raise ValueError("direct_or_flood needs wet_rule limits")
        if cfg.wet_ramp not in ("months", "season", "double"):
            raise ValueError(f"unknown wet_ramp: {cfg.wet_ramp!r}")
        if isinstance(cfg.wet_years, bool) or not isinstance(cfg.wet_years, int) or cfg.wet_years < 1:
            raise ValueError(f"wet_years must be an integer >= 1, not {cfg.wet_years!r}")
        if cfg.wet_years > 1 and (cfg.wet_rule != "limits" or not cfg.wet_adults or cfg.wet_slope is not None):
            raise ValueError("wet_years > 1 needs wet_rule limits, wet_adults and no wet_slope override")
        if cfg.wet_years > 1 and "flood_stress" not in cfg.mortality:
            raise ValueError("wet_years > 1 needs flood_stress in mortality")
        if cfg.seedling_flood not in ("none", "hazard", "gate"):
            raise ValueError(f"unknown seedling_flood: {cfg.seedling_flood!r}")
        if cfg.seedling_flood != "none":
            if not cfg.seedling_stage or cfg.wet_rule != "limits" or cfg.wet_slope is not None:
                raise ValueError("seedling_flood needs seedling_stage, wet_rule limits and no wet_slope override")
            if cfg.seedling_flood == "hazard" and (not cfg.wet_adults or "flood_stress" not in cfg.mortality):
                raise ValueError("seedling_flood='hazard' needs wet_adults and flood_stress in mortality")
            if cfg.seedling_flood == "gate" and not cfg.wet_seedlings:
                raise ValueError("seedling_flood='gate' needs wet_seedlings")
        if cfg.wet_days == "trial_entry" and (cfg.wet_rule != "limits" or not cfg.wet_seedlings or cfg.wet_slope is not None):
            raise ValueError("trial_entry needs wet_rule limits, wet_seedlings and no wet_slope override")
        if cfg.flood_entry and (cfg.wet_rule != "limits" or not cfg.wet_seedlings):
            raise ValueError("flood_entry needs wet_rule limits and wet_seedlings")
        if cfg.wet_slope is not None and cfg.wet_rule != "limits":
            raise ValueError("wet_slope replaces the limits rule's door for pine and birch; it needs wet_rule limits")
        if cfg.crops:
            if not counted:  # with other entry rules far founders take the counted table, so a crop given would not be followed
                raise ValueError("crops needs counted entry (counted_seed or counted_young)")
            if set(dict(cfg.crops)) - set(taxa):
                raise ValueError(f"crops: not taxa here: {sorted(set(dict(cfg.crops)) - set(taxa))}")
            if nought := [t for t, c in cfg.crops if not c > 0]:  # a nought crop stops every kind's entry
                raise ValueError(f"crops: {nought} not over nought; drop the kind instead")
            traits = traits | {"seed_m2": np.array([dict(cfg.crops).get(t, c) for t, c in zip(taxa, traits["seed_m2"])], float)}
        if cfg.young_oak is not None and (cfg.establishment != "counted_young" or cfg.young_oak not in rates.YOUNG_OAK_ENDS or "oak" in dict(cfg.young_m2)):
            raise ValueError(f"young_oak: {sorted(rates.YOUNG_OAK_ENDS)} under establishment counted_young, with oak not also in young_m2")
        if cfg.establishment == "counted_young":
            given = (rates.young_by_seed(list(taxa), cfg.young_end) if cfg.young_end else {}) | dict(cfg.young_m2)
            given |= {"oak": rates.YOUNG_OAK_ENDS[cfg.young_oak]} if cfg.young_oak else {}
            if set(given) - set(taxa):
                raise ValueError(f"young_m2: not taxa here: {sorted(set(given) - set(taxa))}")
            rest = [t for t in taxa if t not in given]
            if rest:
                raise ValueError(f"counted_young: no young a m2 for {rest}; name each in young_m2 (oak may take young_oak)")
            spt = dict(zip(rest, rates.seeds_per_tree(rest, cfg.seeds_per_tree, cfg.seeds_end, cfg.est_light == "score"))) if rest else {}
            self._young_m2 = np.array([given[t] if t in given else c / spt[t] for t, c in zip(taxa, traits["seed_m2"])], float)
            if (self._young_m2 <= 0).any():
                raise ValueError("young_m2 must be positive for every kind")
        if cfg.h_max_set == "huber2019":
            traits["h_max"] = np.where(np.isfinite([h for h, _ in s1]), [h for h, _ in s1], traits["h_max"])
        if cfg.lc_rule == "niinemets_rank":
            traits = dict(traits) | {"lc": lc_by_rank(np.asarray(traits["lc"], float), np.asarray(traits["shade_tol"], float))}
        elif cfg.lc_rule != "source":
            raise ValueError(f"unknown lc_rule {cfg.lc_rule!r}")
        self.traits = traits
        self.params0 = {k: jnp.asarray(v, float) for k, v in rates.bind(traits).items()}
        if cfg.establishment == "counted_young":  # a param, so a fit's points share one compiled step
            self.params0["young_m2"] = jnp.asarray(self._young_m2, float)
        if cfg.browse != "off":
            if cfg.browse not in browse.HELD or cfg.representation != "bins":
                raise ValueError("browse: off | low | middle | high, with bins")
            if cfg.ground_layer != "off" and not {"growth", "cover"} <= set(cfg.ground_fields):
                raise ValueError("browse with a ground layer needs growth and cover in ground_fields")
            if cfg.browse_bramble not in ("unseen", "counted"):
                raise ValueError("browse_bramble: unseen | counted")
            table = browse.SCOTTISH if cfg.browse_choice == "scottish" else browse.HAINICH
            self.browse_choice = jnp.asarray([table.get(t, 1.0) for t in self.taxa], float)
        if cfg.light_curve == "saturating":
            k = rates.k_light_of(list(self.taxa), np.asarray(self.params0["shade_score"], float), cfg.k_light)
            over = dict(cfg.k_light_over)
            k = np.array([over.get(t, kk) for t, kk in zip(self.taxa, k)])
            self.params0["k_light"] = jnp.asarray(k, float)
        if (cfg.leaf_stem != "off" or cfg.leaf_crown) and cfg.canopy not in ("forclim1994", "forclim2009"):
            raise ValueError("leaf_stem and leaf_crown are read only by canopy forclim1994 (leaf_crown also forclim2009)")
        if cfg.leaf_stem != "off" and cfg.canopy != "forclim1994":
            raise ValueError("leaf_stem is read only by canopy forclim1994")
        if cfg.leaf_density_full_cm != 0:
            if cfg.leaf_stem != "forrester2017_density" or not 0 < cfg.leaf_density_full_cm < float("inf"):
                raise ValueError("leaf_density_full_cm requires forrester2017_density and a finite positive diameter")
        if cfg.leaf_stem == "forrester2017":
            p0 = self.params0
            self.leaf_mends = rates.leaf_stem_mends(list(self.taxa), np.asarray(p0["fol_c2"]), np.asarray(p0["fol94_a1"]), np.asarray(p0["fol94_a2"]))
            a1, a2 = np.array(p0["fol94_a1"], float), np.array(p0["fol94_a2"], float)
            for i, t in enumerate(self.taxa):
                if t in self.leaf_mends:
                    a1[i], a2[i] = self.leaf_mends[t][:2]
            self.params0["fol94_a1"], self.params0["fol94_a2"] = jnp.asarray(a1), jnp.asarray(a2)
        elif cfg.leaf_stem in ("forrester2017_stand", "forrester2017_density"):
            density = cfg.leaf_stem == "forrester2017_density"
            lines = rates.LEAF_DENSITY if density else rates.LEAF_STAND
            p0 = self.params0
            a1, a2, slope = np.array(p0["fol94_a1"], float), np.array(p0["fol94_a2"], float), np.zeros(self.T)
            for i, t in enumerate(self.taxa):
                if t in lines:
                    a, b, c, slope[i] = lines[t]
                    a1[i], a2[i] = 2 * c * np.exp(a) / float(p0["fol_c2"][i]), b
            self.params0 |= {"fol94_a1": jnp.asarray(a1), "fol94_a2": jnp.asarray(a2), ("leaf_density" if density else "leaf_ba"): jnp.asarray(slope)}
        elif cfg.leaf_stem != "off":
            raise ValueError("leaf_stem: off | forrester2017 | forrester2017_stand | forrester2017_density")
        if cfg.light_spots < 0 or not 0 <= cfg.light_spots_keep <= 1:
            raise ValueError("light_spots: 0 or more; light_spots_keep: 0 to 1")
        if cfg.light_spots > 0:
            if cfg.representation != "individuals" or cfg.cohort_sizes or cfg.establishment not in ("counted_seed", "counted_young") or cfg.entry_cap != "none":
                raise ValueError("light_spots needs single trees (individuals, no cohort_sizes) entering by count with entry_cap none")
            self._spots = tuple(jnp.asarray(a) for a in rates.spot_table(cfg.light_spots))
        if cfg.side_light not in ("none", "swap"):
            raise ValueError("side_light: none | swap")
        if cfg.side_light == "none" and (cfg.side_b != rates.SIDE_B or cfg.side_ground != rates.SIDE_GROUND):
            raise ValueError("side_b and side_ground belong to side_light swap")
        if cfg.side_light == "swap" and cfg.patch_m2 is None:
            raise ValueError("side_light swap: stands of one known width, so set patch_m2")
        if cfg.growth_budget not in ("off", "light"):
            raise ValueError("growth_budget: off | light")
        self.params0["gb_eps"] = jnp.asarray(rates.budget_eps(list(self.taxa)))
        if cfg.establishment == "counted_seed":  # a run-time number, so one process can try many
            try:
                self.params0["seeds_per"] = jnp.asarray(rates.seeds_per_tree(list(self.taxa), cfg.seeds_per_tree, cfg.seeds_end, cfg.est_light == "score"), float)
            except ValueError:  # a kind has none: refused at the first entry, for planting alone needs no seed
                pass
        if cfg.soil_food in ("esc", "measured"):
            if cfg.very_poor in ("growth", "both"):
                raise ValueError("soil_food and very_poor's growth are the same brake on bog: use one")
            food = rates.soil_food_rows(list(self.taxa), cfg.soil_food_under, cfg.soil_food == "measured", cfg.soil_food_lent)
            self.params0 |= {f"sf{i}": jnp.asarray(food[:, i]) for i in range(food.shape[1])}
        elif cfg.soil_food != "off":
            raise ValueError("soil_food: off | esc | measured")
        elif cfg.soil_food_lent:
            raise ValueError("soil_food_lent lends rows of soil_food, which is off")
        if cfg.drought_form == "line":
            names = list(self.taxa)
            if bad := (set(dict(cfg.drought_b)) | set(cfg.drought_keep)) - set(names):
                raise ValueError(f"drought line: not taxa here: {sorted(bad)}")
            self.params0 |= {"dl_b": jnp.asarray(rates.drought_line_b(names, cfg.drought_end, cfg.drought_slopes, cfg.drought_b)),
                             "dl_keep": jnp.asarray([float(t in cfg.drought_keep) for t in names]),
                             "dl_young": jnp.full(len(names), float(cfg.drought_young))}
        if cfg.disease:
            self.params0 |= rates.disease_params(list(self.taxa), cfg.disease, cfg.ash_inherit and cfg.ash_inherit[1])
        if cfg.beech_cold not in (None, *rates.BEECH_COLD):
            raise ValueError(f"beech_cold: None | {' | '.join(rates.BEECH_COLD)}, not {cfg.beech_cold!r}")
        self.params0["bc_f"] = jnp.asarray([rates.BEECH_COLD[cfg.beech_cold] if cfg.beech_cold and t == "beech" else 1.0 for t in self.taxa])
        if cfg.young_slow:
            self.params0["ys_who"] = jnp.asarray([{"birch": 1, "pine": 2}.get(t, 0) for t in self.taxa])
        if "growth_table" in cfg.mortality:
            rows = rates.growth_death_rows(list(self.taxa))
            self.params0 |= {f"gd{i}": jnp.asarray(rows[:, i]) for i in range(rows.shape[1])}
        if "growth_size" in cfg.mortality:
            rows = rates.growth_death_size_rows(list(self.taxa))
            self.params0 |= {f"gs{z}_{i}": jnp.asarray(rows[:, z, i]) for z in range(rows.shape[1]) for i in range(rows.shape[2])}
        lc = dict(cfg.leaf_crown)
        if set(lc) - set(self.taxa):
            raise ValueError(f"leaf_crown: not taxa here: {sorted(set(lc) - set(self.taxa))}")
        self.params0["leaf_crown"] = jnp.asarray([float(lc.get(t, 0.0)) for t in self.taxa])
        if cfg.young_shade not in ("counted", "petritan", "measured"):
            raise ValueError("young_shade: counted | petritan | measured")
        if cfg.young_shade != "counted" and cfg.young_light != "counted":
            raise ValueError("young_shade petritan and measured need young_light=counted")
        if cfg.young_shade == "petritan" and cfg.shade_death != "kin":
            raise ValueError("young_shade petritan needs shade_death=kin")
        if cfg.young_shade == "measured":
            yd = rates.young_death_measured(list(self.taxa), cfg.young_beech)
            self.params0 |= {k: jnp.asarray(v) for k, v in zip(("yd_c", "yd_a", "yd_s", "yd_on"), yd)}
        if cfg.shade_death == "kin":
            kin = rates.death_kin(list(self.taxa), np.asarray(self.params0["shade_score"], float))
            self.params0["shade_h5"] = jnp.asarray([rates.SHADE_CURVES[a][0] for a, _ in kin], float)
            self.params0["shade_s"] = jnp.asarray([rates.SHADE_CURVES[a][1] for a, _ in kin], float)
        if cfg.est_light == "score":
            self.params0["est_bar"] = rates.score_bar(self.params0["shade_score"])
        elif cfg.est_light != "kly94":
            raise ValueError("est_light: kly94 | score")
        if cfg.crowns != "today":
            if cfg.crowns not in ("counted", "crowded"):
                raise ValueError("crowns: today | counted | crowded")
            if cfg.canopy not in ("forclim1994", "forclim2009") or cfg.crown_elm not in ("own", "lime") or cfg.crown_ash not in ("own", "hemery"):
                raise ValueError("crowns counted move seed and shares (and a stool's leaf under leaf_crown): under canopy forclim1994 | forclim2009; crown_elm own | lime; crown_ash own | hemery")
            self.params0 |= {k: jnp.asarray(v) for k, v in rates.crown_counted_params(list(self.taxa), cfg.crowns, cfg.crown_hazel_cm2, cfg.crown_elm, cfg.crown_ash).items()}
        elif cfg.crown_hazel_cm2 != rates.HAZEL_TRUNK_CM2 or cfg.crown_elm != "own" or cfg.crown_ash != "own":
            raise ValueError("crown_hazel_cm2, crown_elm and crown_ash belong to crowns counted | crowded")
        if cfg.young_shade_light is not None and cfg.young_light != "counted":
            raise ValueError("young_shade_light: the light-demanders' young shade death, under young_light counted")
        if cfg.young_hazel_seed is not None and (cfg.young_light != "counted" or cfg.young_hazel_l0 is None):
            raise ValueError("young_hazel_seed: hazel's light from seed beside its grown bush's, under young_light counted with young_hazel_l0")
        if cfg.young_light == "counted":
            if cfg.growth_state != "diameter":
                raise ValueError("young_light counted needs growth_state diameter")
            if "shade_young" not in cfg.mortality:
                raise ValueError("young_light counted: name 'shade_young' among mortality")
            if cfg.young_lent not in ("with_ash", "without_ash") or cfg.young_k not in ("today", "low"):
                raise ValueError("young_lent: with_ash | without_ash; young_k: today | low")
            tab = rates.young_l0_table(list(self.taxa), np.asarray(self.params0["shade_score"], float), cfg.young_lent, cfg.young_hazel_l0, cfg.young_hazel_seed)
            self.params0 |= {f"yl{j}": jnp.asarray(tab[:, j], float) for j in range(3)}
            self.params0["est_bar"] = rates.young_l0_at(jnp.asarray(rates.YOUNG_ENTRY_H), *(self.params0[f"yl{j}"] for j in range(3)))
            if cfg.young_hazel_seed is not None and "hazel" in self.taxa:  # hazel enters only where its seedlings live
                self.params0["est_bar"] = self.params0["est_bar"].at[list(self.taxa).index("hazel")].set(cfg.young_hazel_seed)
            if "k_light" not in self.params0:
                k = rates.k_light_of(list(self.taxa), np.asarray(self.params0["shade_score"], float), cfg.k_light)
                over = dict(cfg.k_light_over)
                self.params0["k_light"] = jnp.asarray([over.get(t, kk) for t, kk in zip(self.taxa, k)], float)
            if cfg.young_k == "low":  # elm's k by its counted height growth at its darkest light (rates.YOUNG_K_LOW)
                k = np.array(self.params0["k_light"], float)
                k = np.array([rates.YOUNG_K_LOW.get(t, kk) for t, kk in zip(self.taxa, k)])
                self.params0["k_light"] = jnp.asarray(k, float)
        elif cfg.young_light != "forclim":
            raise ValueError("young_light: forclim | counted")
        elif "shade_young" in cfg.mortality:
            raise ValueError("shade_young needs young_light counted")
        if cfg.poor_peat_entry:
            if cfg.very_poor not in ("entry", "both"):
                raise ValueError("poor_peat_entry needs very_poor in ('entry', 'both')")
            for t, v in cfg.poor_peat_entry:  # tests of an assumed entry share against the library's
                if t not in self.taxa:
                    raise ValueError(f"poor_peat_entry: unknown taxon {t!r}")
                fv = float(v)
                if not np.isfinite(fv) or not 0.0 <= fv <= 1.0:
                    raise ValueError(f"poor_peat_entry: share for {t!r} must be in [0, 1], not {v!r}")
                self.params0["poor_peat_entry"] = self.params0["poor_peat_entry"].at[list(self.taxa).index(t)].set(fv)
        if cfg.storm_rule in ("gales_winter", "gales_pulse_winter"):
            unknown = set(self.taxa) - rates.WINTER_DRAG.keys()
            if unknown:
                raise ValueError(f"missing winter drag for {sorted(unknown)}")
            self.params0["drag_scale"] = jnp.asarray([rates.WINTER_DRAG[t] for t in self.taxa], float)
        if cfg.storm_rule == "gales_edge":
            self.params0["edge_pine"] = jnp.asarray([t == "pine" for t in self.taxa], float)
        if cfg.storm_rule == "gales_roots":
            self.params0["sway_conifer"] = jnp.asarray([t in ("pine", "spruce") for t in self.taxa], float)
            self.params0["root_hold"] = jnp.asarray([rates.PINE_HOLD if t == "pine" else 1.0 for t in self.taxa])
        if cfg.gales and "spruce" in self.taxa:
            curves = jnp.asarray([rates._drag_curve(t) for t in self.taxa], float)
            self.params0["drag_c"], self.params0["drag_n"] = curves.T
        self.params0["creg"] = jnp.asarray([rates.creg(t) for t in self.taxa], float)
        if cfg.seedling_wet is not None and not cfg.seedling_stage:
            raise ValueError("seedling_wet slows seedlings: it needs seedling_stage")
        if cfg.seedling_stage:
            if cfg.seedling_end not in ("hill", "lowland"):
                raise ValueError("seedling_end: hill | lowland")
            if cfg.seedling_wet not in (None, "pine", "birch", "hard", "kind", "paired", "steady", "sown", "sown_pine"):
                raise ValueError(f"seedling_wet: None | pine | birch | hard | kind | paired | steady | sown | sown_pine, not {cfg.seedling_wet!r}")
            yrs = rates.SEEDLING_YEARS_HILL if cfg.seedling_end == "hill" else rates.SEEDLING_YEARS
            if cfg.seedling_pace not in (None, *rates.SEEDLING_PACE_PINE):
                raise ValueError(f"seedling_pace: None | {' | '.join(rates.SEEDLING_PACE_PINE)}")
            S = len(rates.SEEDLING_EDGES) - 1
            self.params0["sd_pace"] = jnp.asarray([rates.SEEDLING_PACE_PINE[cfg.seedling_pace] if cfg.seedling_pace and t == "pine"
                                                   else (1.0,) * S for t in self.taxa], float)
            self.params0["sd_years"] = jnp.asarray([yrs.get(t, np.nan) for t in self.taxa], float)
            self.params0["sd_shade"] = jnp.asarray([rates.SEEDLING_SHADE[rates.SEEDLING_SHADE_AS.get(t, t)] if t in rates.SEEDLING_YEARS
                                                    else rates.SEEDLING_SHADE["birch"] for t in self.taxa], float)
            self._seedling_death = rates.SEEDLING_DEATH if cfg.seedling_death is None else cfg.seedling_death
            if cfg.count_once in ("standing", "pine_four"):  # seedlings entering for each young tree the count holds
                if cfg.count_once == "pine_four":
                    if list(self.taxa) != ["pine"]:
                        raise ValueError("pine_four needs pine alone")
                    self._sd_enter = np.array([(1 - self._seedling_death) ** -rates.PINE_COUNT_YEARS])
                else:
                    self._sd_enter = 1 / rates.seedling_lives(np.asarray(self.params0["sd_years"]), np.asarray(self.params0["sd_pace"]), self._seedling_death)
                over = [t for t, e, y, c in zip(self.taxa, self._sd_enter, self._young_m2, np.asarray(self.params0["seed_m2"])) if e * y > c]
                if over:
                    raise ValueError(f"count_once={cfg.count_once!r}: more seedlings than seeds for {over}; lower seedling_death or young_m2")
        if cfg.split_follow and cfg.height_growth != "split":
            raise ValueError("split_follow needs height_growth='split'")
        if cfg.split_room and cfg.height_growth != "split":
            raise ValueError("split_room needs height_growth='split'")
        if cfg.open_pace and cfg.height_growth != "split":
            raise ValueError("open_pace needs height_growth='split'")
        if cfg.height_growth == "split":
            if cfg.growth_state != "diameter" or cfg.representation != "individuals":
                raise ValueError("height_growth='split' needs growth_state='diameter' and individuals")
            hm = np.asarray(self.params0["h_max"], float)
            b_, c_ = rates.top_height_params(self.taxa, hm, cfg.hazel_seed_lag)
            self.params0["th_b"], self.params0["th_c"] = jnp.asarray(b_, float), jnp.asarray(c_, float)
            tp = "_tp" if cfg.kla_source == "treepars2" else ""
            s0 = rates.ALLOM_S if cfg.allometry == "fixed" else np.asarray(self.params0["s_min" + tp], float)
            peak = np.full(len(hm), np.nan)  # a peak fitted to height (kg_peak_obs) is spent on height here; only a measured one stays
            if cfg.yew_measured and "yew" in self.taxa:
                peak[list(self.taxa).index("yew")] = rates.YEW_MEASURED["kg_peak"]
            kg_s = rates.kg_g1(hm, np.broadcast_to(s0, hm.shape), peak)
            if cfg.open_pace:
                s_ = np.broadcast_to(s0, hm.shape)
                kg_s = np.array([rates.kg_open(hm[i], float(s_[i]), b_[i], c_[i], *rates.white_core(t))
                                 if t in rates.WHITE_OPEN else kg_s[i] * rates.WHITE_OPEN_AS for i, t in enumerate(self.taxa)])
            self.params0["kg_split"] = jnp.asarray(kg_s, float)
        elif cfg.height_growth == "top_height":
            if cfg.growth_state != "diameter":
                raise ValueError("height_growth='top_height' needs growth_state='diameter'")
            hm = np.asarray(self.params0["h_max"], float)
            b_, c_ = rates.top_height_params(self.taxa, hm, cfg.hazel_seed_lag)
            self.params0["th_b"], self.params0["th_c"] = jnp.asarray(b_, float), jnp.asarray(c_, float)
            tp = "_tp" if cfg.kla_source == "treepars2" else ""
            s0 = rates.ALLOM_S if cfg.allometry == "fixed" else np.asarray(self.params0["s_min" + tp], float)
            self.params0["kg_cap"] = jnp.asarray(rates.kg_g1(hm, s0, np.full(len(hm), rates.TOP_HEIGHT_CAP)), float)
            self.params0["d_cap"] = jnp.asarray(rates.d_at_peak(hm, np.broadcast_to(s0, hm.shape)), float)
        elif cfg.height_growth != "kg":
            raise ValueError(f"unknown height_growth {cfg.height_growth!r}")
        if cfg.resprout not in ("none", "stump"):
            raise ValueError("resprout: none | stump")
        if cfg.top_kill not in ("off", "split", "all"):
            raise ValueError("top_kill: off | split | all")
        if cfg.top_kill != "off" and cfg.resprout != "stump":
            raise ValueError("top_kill needs resprout='stump'")
        if cfg.sprout_rates and cfg.resprout != "stump":
            raise ValueError("sprout_rates needs resprout='stump'")
        if cfg.resprout == "stump":
            if cfg.growth_state != "diameter" or (cfg.representation == "individuals" and cfg.cohort_sizes):
                raise ValueError("resprout='stump' needs growth_state='diameter' and no cohort_sizes")
            if cfg.sprout_table not in ("stumps", "2015"):
                raise ValueError("sprout_table: stumps | 2015")
            p_ = self.live(self.params0) if hasattr(self, "derived") else self.params0
            g_s, kg = self._slope(p_, 1.0)
            hm = np.asarray(p_["h_max"], float)
            g_s = np.broadcast_to(np.asarray(g_s, float), hm.shape).copy()
            ma = np.asarray(traits["max_age"], float)
            table = {"stumps": rates.SPROUT_STUMPS, "2015": rates.SPROUT}[cfg.sprout_table]
            rates_override = dict(cfg.sprout_rates)
            if bad := [k for k, v in rates_override.items() if not (np.isfinite(v) and v >= 0)]:
                raise ValueError(f"sprout_rates must be finite and >= 0: {bad}")
            if bad := [k for k, v in rates_override.items() if v > 0 and k not in table]:
                raise ValueError(f"sprout_rates: {bad} not in sprout_table={cfg.sprout_table!r}")
            sp = [(float(rates_override[t]), *table[t][1:]) if t in rates_override and t in table else table.get(t, (0.0, 0, 0))
                  for t in self.taxa]
            a1 = np.array([int(min(s_[2] if s_[2] is not None else m, m)) if s_[0] > 0 else 1 for s_, m in zip(sp, ma)])
            if cfg.height_growth == "top_height":
                ds = rates.grow_top_height_np(hm, np.asarray(p_["th_b"], float), np.asarray(p_["th_c"], float), g_s,
                                              np.asarray(p_["kg_cap"], float), np.asarray(p_["d_cap"], float), int(a1.max()))
            else:
                ds, _ = rates._grow_np(hm, np.broadcast_to(np.asarray(kg, float), hm.shape).copy(), g_s, int(a1.max()))
            ix = np.arange(len(sp))
            dmax = np.asarray(p_["d_max"], float)
            on = [not cfg.sprout_taxa or t in cfg.sprout_taxa for t in self.taxa]
            self.params0["sprout_p"] = jnp.asarray([s_[0] * o for s_, o in zip(sp, on)], float)
            if cfg.sprout_from == "age":  # a stem too small to have a stool's store does not sprout
                a0 = np.array([s_[1] if s_[0] > 0 else 1 for s_ in sp])
                self.params0["sprout_d0"] = jnp.asarray(np.minimum(ds[a0 - 1, ix], dmax), float)
            elif cfg.sprout_from == "recruit":
                self.params0["sprout_d0"] = jnp.full(len(sp), rates.D_REC, float)
            else:
                raise ValueError("sprout_from: age | recruit")
            self.params0["sprout_d1"] = jnp.asarray(np.minimum(ds[a1 - 1, ix], dmax), float)
            by_d = rates.SPROUT_BY_D if cfg.sprout_table == "stumps" else {}
            self._sprout_by_d = [(i, by_d[t]) for i, t in enumerate(self.taxa) if t in by_d and t not in rates_override]
            self.params0["stool_keep"] = jnp.asarray([float(cfg.stool_keep and t in rates.STOOL_D) for t in self.taxa], float)
        if cfg.stool_keep and cfg.resprout != "stump":
            raise ValueError("stool_keep needs resprout='stump'")
        if cfg.stool_life is not None:
            if cfg.stool_life not in rates.STOOL_LIFE:
                raise ValueError(f"stool_life: {' | '.join(rates.STOOL_LIFE)} | None")
            if cfg.young_light != "counted" or cfg.growth_state != "diameter" or cfg.representation != "individuals" or cfg.cohort_sizes or cfg.dbh_growth != "allometric":
                raise ValueError("stool_life needs individuals growing by diameter, with young_light counted")
            if cfg.stool_keep or cfg.stool_size or cfg.dead_wood:
                raise ValueError("stool_life goes with neither stool_keep nor stool_size (each is another stool), and sends no shed stems to dead_wood")
            if "slow_growth_forclim" not in cfg.mortality:
                raise ValueError("stool_life takes the place of slow_growth_forclim for shaded bushes; name it among mortality")
            self.params0["stool_life"] = jnp.asarray([float(t in rates.STOOL_D) for t in self.taxa], float)
        if cfg.stool_size:
            if cfg.growth_state != "diameter":
                raise ValueError("stool_size needs growth_state='diameter'")
            self.params0["d_stool"] = jnp.asarray([rates.STOOL_D.get(t, np.inf) for t in self.taxa], float)
        if cfg.mortality_form == "size_at_age":  # on the growth rule in force, never past the record size d_max
            p_ = self.live(self.params0) if hasattr(self, "derived") else self.params0
            g_s, kg = self._slope(p_, 1.0)
            ages = np.asarray(traits["max_age"], float).astype(int)
            hm = np.asarray(p_["h_max"], float)
            g_s = np.broadcast_to(np.asarray(g_s, float), ages.shape).copy()
            if cfg.height_growth == "top_height":
                ds = rates.grow_top_height_np(hm, np.asarray(p_["th_b"], float), np.asarray(p_["th_c"], float), g_s,
                                              np.asarray(p_["kg_cap"], float), np.asarray(p_["d_cap"], float), int(ages.max()))
            else:
                ds, _ = rates._grow_np(hm, np.broadcast_to(np.asarray(kg, float), ages.shape).copy(), g_s, int(ages.max()))
            d_age = np.minimum(ds[ages - 1, np.arange(len(ages))], np.asarray(p_["d_max"], float))
            self.params0["d_age"] = jnp.asarray(d_age, float)
        elif cfg.mortality_form not in ("size", "size_plus_age"):
            raise ValueError(f"unknown mortality_form {cfg.mortality_form!r}")
        self.lc_mean = float(np.mean(traits["lc"]))  # Didion's kLCPmean, here over this library's taxa
        self._d0_rec = rates.D_REC - float(rates.dbh(jnp.asarray(rates.H0), 1.0 + rates.H0)) if cfg.growth_state == "diameter" else 0.0
        # parameters that the config derives from another, every step, so the source is the one live knob
        self.derived = {}
        if cfg.drought_scale == "forclim":
            self.derived["alpha_min"] = ("kdrtol", lambda q: 1.0 - q["kdrtol"])
        if cfg.gdd_scale == "forclim1994":
            self.derived["gdd_min"] = ("kddmin94", lambda q: q["kddmin94"])
        elif cfg.gdd_scale in ("forclim", "forclim1994_sum"):
            self.derived["gdd_min"] = ("kddmin", lambda q: q["kddmin"])
        for k in self.derived:
            del self.params0[k]
        if cfg.exposure_height:
            self.params0["yc_b"] = jnp.asarray([rates.HEIGHT_BY_YC.get(t, rates.HEIGHT_BY_YC_AS) for t in taxa], float)
        if cfg.esc_climate:
            rated = [rates.ESC_LOANS.get(t, t) for t in taxa]
            for t, donor in zip(taxa, rated):
                if donor not in rates.ESC_WARM or donor not in rates.ESC_WIND:
                    raise ValueError(f"esc_climate needs warmth and wind ratings or a named loan for {t}")
            for key, table in (("esc_w", rates.ESC_WARM), ("esc_d", rates.ESC_WIND)):
                for j, name in enumerate(("vs", "u")):
                    self.params0[f"{key}_{name}"] = jnp.asarray([table[t][j] for t in rated], float)
        self.wet = jnp.asarray([c.wetness for c in self.classes], float)
        self.treeless = jnp.asarray([float(c.treeless) for c in self.classes])
        self.mort = [get("mortality", m).fn for m in cfg.mortality]
        if self.dbh_bins:  # class 0 is centred on D_REC, so recruits grow from the diameter they enter at
            self.dx = (cfg.d_top - rates.D_REC) / (cfg.n_bins - 0.5)
            self.d_bins = jnp.asarray(rates.D_REC + self.dx * np.arange(cfg.n_bins))
            self.bin_substeps = max(1, int(np.ceil(rates.DD_TOP / self.dx)))
            self.mean_bins = cfg.bin_move == "mean"
            if self.mean_bins:
                lo = max(rates.D_REC - 4 * max(cfg.sapling_dbh_sd, 0.05), 0.5)
                top = np.asarray(traits["d_max"], float) if cfg.bin_top == "d_max" else np.full(self.T, cfg.d_top)
                self.d_edges = np.stack([np.geomspace(lo, t, cfg.n_bins + 1) for t in top])  # (T, K + 1)
                self.d_bins = jnp.asarray(np.sqrt(self.d_edges[:, :-1] * self.d_edges[:, 1:]))
                self.d_edges[:, -1] = np.inf
                self._lo, self._ratio = lo, np.log(top / lo) / cfg.n_bins
        elif cfg.representation == "bins":
            # bin 0 is centred on H0, so recruits grow from the height they enter at
            self.dh = (cfg.h_top - rates.H0) / (cfg.n_bins - 0.5)
            self.h_bins = jnp.asarray(rates.H0 + self.dh * np.arange(cfg.n_bins))
            g_max = float(np.max(self.params0["r"] * self.params0["h_max"] / 4))
            self.bin_substeps = max(1, int(np.ceil(g_max / self.dh)))
            lay = np.asarray(rates.layer_of(np.asarray(self.h_bins)))
            self.bin_layer = jnp.asarray(np.eye(rates.N_LAYERS)[lay])  # (K, L)
            self.bin_layer_idx = jnp.asarray(lay)
        if cfg.ground_layer != "off":
            self.gl_names, gp, _ = ground_layer.load(cfg.ground_kinds)
            self.gl_warm = bool(np.any(np.asarray(gp["warm_hi"]) > 0))
            self.gl = {k: jnp.asarray(v, float) for k, v in gp.items()}
        if cfg.bird_target not in ("uniform", "light", "open"):
            raise ValueError("bird_target: uniform | light | open")
        if cfg.bird_target != "uniform" and (cfg.bird_carry == "off" or cfg.dispersal == "none"):
            raise ValueError("bird_target requires bird_carry != 'off' and dispersal != 'none'")
        if cfg.pine_local is not None and (cfg.dispersal != "two_dt" or "pine" not in self.taxa):
            raise ValueError("pine_local requires pine and two_dt dispersal")
        if cfg.dispersal != "none":
            K, self.radius = kernels(cfg.dispersal, np.asarray(self.params0["disp_m"]), cell_m, cfg.support_m)
            if cfg.pine_local is not None:
                scale, share = cfg.pine_local
                pine = self.taxa.index("pine")
                if not (0 < scale < float(self.params0["disp_m"][pine]) and 0 < share <= 1):
                    raise ValueError("pine_local needs a positive scale below disp_m and a share in (0, 1]")
                local, _ = kernels(cfg.dispersal, [scale], cell_m, cfg.support_m)
                K[pine] = share * local[0] + (1 - share) * K[pine]
            self.K, self.K_jay, self.K_rook = K, None, None
            if cfg.bird_carry != "off":
                share = BIRD_SHARE[cfg.bird_carry]
                ways = ["jay"] + (["nutcracker"] if cfg.nutcracker else [])
                jay_on = np.zeros(len(self.taxa))
                for way in ways:
                    kinds, lo, hi = BIRD_HOPS[way]
                    if way == "jay" and not cfg.jay_beech:
                        kinds = tuple(k for k in kinds if k != "beech")
                    ring = hop_kernel(lo, hi, cell_m, self.radius)
                    if way == "jay" and cfg.bird_target != "uniform":
                        if cfg.tiles:
                            raise ValueError("directed bird caching is not tiled")
                        for t in (self.taxa.index(k) for k in kinds if k in self.taxa):
                            K[t] = (1 - share) * K[t]
                            jay_on[t] = share
                        if jay_on.any():
                            self.K_jay = ring[None] * np.ones((len(self.taxa), 1, 1))
                    else:
                        for t in (self.taxa.index(k) for k in kinds if k in self.taxa):
                            K[t] = (1 - share) * K[t] + share * ring
                            jay_on[t] *= 1 - share
                kinds, lo, hi = BIRD_HOPS["rook"]
                if not cfg.rook_oak:
                    kinds = ()
                kinds += ("hazel",) if cfg.rook_hazel else ()
                if any(k in self.taxa for k in kinds):
                    if cfg.tiles:
                        raise ValueError("rooks' hops are not tiled")
                    on = np.array([float(t in kinds) for t in self.taxa])
                    self.K_rook = hop_kernel(lo, hi, cell_m, self.radius)[None] * np.ones((len(self.taxa), 1, 1))
                    self.rook_share = jnp.asarray(on * share)
                    self.K = K * (1 - (on * share)[:, None, None])
                    jay_on = jay_on * (1 - on * share)
                else:
                    self.K = K
                if self.K_jay is not None:
                    self.jay_share = jnp.asarray(jay_on)
        else:
            self.K, self.K_jay, self.K_rook, self.radius = None, None, None, 0

    # ---- state -----------------------------------------------------------------------------------

    def init_state(self, lead: tuple[int, ...], frac, soil0=None, slots: int | None = None):
        C, T = self.C, self.T
        wood = {}
        if self.cfg.dead_wood:
            empty = jnp.zeros(lead + (C, T, len(rates.WOOD_EDGES) + 1))
            wood = dict(standing=empty, lying=empty, decayed=empty)
        frac = jnp.asarray(frac, float)
        soil = jnp.full(lead + (C,), self.cfg.soil_start) if soil0 is None else jnp.asarray(soil0)
        if self.cfg.representation == "bins":
            z = jnp.zeros(lead + (C, T, self.cfg.n_bins))
            st = {"n": z, "slow": jnp.zeros(z.shape + (SLOW_CLASSES,)), "soil": soil, "frac": frac}
            st = st | {"h": z} if self.dbh_bins else st
            st = st | {"d": z} if self.mean_bins else st
            st = st | ({"dd_bar": z.astype(jnp.float32), "dd_n": z.astype(jnp.float32)} if self.cfg.growth_mean else {})
            return (st | wood | self._gl_init(lead) | ({"rec_last": jnp.zeros(lead + (C, T))} if self.cfg.browse != "off" else {})
                    | ({"sdl": jnp.zeros(lead + (C, T, len(rates.SEEDLING_EDGES) - 1))} if self.cfg.seedling_stage else {})
                    | ({"wet_streak": jnp.zeros(lead + (C, T), jnp.int32)} if self.cfg.wet_years > 1 else {}))
        M = self.cfg.slots if slots is None else slots
        st = {
            "h": jnp.zeros(lead + (C, M)),
            "n": jnp.zeros(lead + (C, M)),
            "tx": jnp.zeros(lead + (C, M), jnp.int32),
            "slow": jnp.zeros(lead + (C, M)),
            "soil": soil,
            "frac": frac,
        }
        if self.cfg.disease_arrival is not None:
            st.update(self.absent_diseases(lead))
        carry = self.cfg.dbh_growth != "allometric" or self.cfg.growth_state == "diameter" or self.cfg.mortality_size
        mean = {k: jnp.zeros(lead + (C, M), jnp.float32) for k, on in (("dd_bar", self.cfg.growth_mean), ("dd_bar5", self.cfg.young_slow or self.cfg.slow_mean)) if on}
        mean = mean | ({"dd_n": jnp.zeros(lead + (C, M), jnp.int8)} if mean else {})
        st = st | ({"sdl": jnp.zeros(lead + (C, self.T, len(rates.SEEDLING_EDGES) - 1))} if self.cfg.seedling_stage else {})
        st = st | ({"wet_streak": jnp.zeros(lead + (C, self.T), jnp.int32)} if self.cfg.wet_years > 1 else {})
        st = st | ({"tol": jnp.zeros(lead + (C, M), jnp.float32)} if "ash_dieback" in self.cfg.mortality else {})
        st = self._unselected(st, 0.0) if self.cfg.ash_inherit is not None else st
        return (st | ({"d0": jnp.zeros(lead + (C, M))} if carry else {}) | ({"vig": jnp.zeros(lead + (C, M))} if self.cfg.vigour_sd > 0 else {})
                | ({"spot": jnp.zeros(lead + (C, M))} if self.cfg.light_spots > 0 else {})
                | mean | wood | self._gl_init(lead))

    def _gl_init(self, lead):
        return ground_layer.init(lead, self.C, len(self.gl_names), self.cfg.ground_fields) if self.cfg.ground_layer != "off" else {}

    def _ground(self, state, f, floor, p, gcell, seed, year, cls=None):
        """The ground layer's year under this year's tree floor light. Returns (state, establishment factor (..., C))."""
        site, on = self._ground_site(state, f, floor, p, cls)
        gs = {k: state[k] for k in ground_layer.STATE}
        hu = self._eh(rng.cell_hash(gcell, seed, year, P_GROUND), (len(self.gl_names),), cls)
        gs, est = ground_layer.year(gs, f["tas"][..., None, :], floor, site, on, self.gl, rng.uniform(hu),
                                       self.cfg.ground_fields, self.cell_m)
        return state | gs, est

    def ground_month(self, state, f, m, p, gcell, seed, year, much=1.0):
        """Month m (0 = January, a Python int) of the ground layer under last year's floor light (gl_floor); arrivals
        at m = 0. Returns (state, row (..., C, K, len(ground_layer.FIELDS)) per ha of stand)."""
        p = self.live(p)
        floor = state["gl_floor"]
        site, on = self._ground_site(state, f, floor, p)
        gs = {k: state[k] for k in ground_layer.STATE}
        if m == 0:
            hu = self._eh(rng.cell_hash(gcell, seed, year, P_GROUND), (len(self.gl_names),), None)
            gs = gs | {"gl_here": ground_layer.arrive(gs, self.gl, rng.uniform(hu), self.cell_m), "gl_est": jnp.zeros_like(gs["gl_est"])}
        gs, row, e = ground_layer.month(gs, m, f["tas"][..., None, m], floor, site, on, self.gl, much=much)
        keep = jnp.stack([row[..., ground_layer.FIELDS.index(k)] for k in self.cfg.ground_fields], -1)
        gs = gs | {"gl_month": gs["gl_month"].at[..., m, :].set(keep), "gl_est": gs["gl_est"] + e}
        return state | gs, row

    def _ground_site(self, state, f, floor, p, cls=None):
        env = self._env(f, state, -jnp.log(jnp.maximum(floor, 1e-30)), p, cls)
        moisture = jnp.broadcast_to(env["moisture"], floor.shape + (self.T,)).mean(-1)[..., None]
        wet = jnp.broadcast_to(env["wetness"], floor.shape + (1,))
        base = jnp.broadcast_to(env["base_status"], floor.shape + (1,))
        site = ground_layer.site_factor(moisture, wet, base, self.gl)
        if "gdd5" in f:  # times 1 for kinds without warm_hi
            site = site * ground_layer.warmth(jnp.broadcast_to(jnp.asarray(f["gdd5"])[..., None], floor.shape)[..., None], self.gl)
        if self.cfg.fertility == "forclim1994":
            site = site * rates.f_nitrogen(jnp.broadcast_to(f.get("n_avail", self.cfg.n_avail), floor.shape), self.gl["ntol"])
        return site, (state["frac"] > 0) * (1 - self._cw(self.treeless, cls))

    # ---- helpers ---------------------------------------------------------------------------------

    def draw_tolerance(self, state, gcell, seed, year):
        """The state of a wood grown without ash dieback, each tree given the draw that says whether the disease spares it."""
        u = rng.uniform(self._eh(rng.cell_hash(gcell, seed, year, P_TOLERANT), state["n"].shape[-1:], None, slots=True))
        state = state | {"tol": u.astype(jnp.float32)}
        if self.cfg.ash_inherit is not None:
            v = rng.uniform(self._eh(rng.cell_hash(gcell, seed, year, P_ASH_PASSED), state["n"].shape[-1:], None, slots=True))
            state = self._unselected(state, self.cfg.ash_inherit[0] ** 0.5 * _normal(v))
        return state

    def _unselected(self, state, a):
        """The state with each tree's a (rates.spared_line), and its waiting ash seedlings as a pool from unselected parents."""
        state = state | {"ash_a": jnp.broadcast_to(a, state["n"].shape).astype(jnp.float32)}
        if "sdl" in state:
            w = state["sdl"][..., list(self.taxa).index("ash"), :]
            z = jnp.zeros_like(w)
            state = state | {"ash_young": jnp.stack([z, z, z, z, z, z, w, z, w * self.cfg.ash_inherit[0]], -2)}  # the last of rates.ASH_POOLS
        return state

    def _ash_parents(self, state, seeds, could):
        """Sums of 1, a and a^2 over ash: by seed set on each stand (..., C, 3), and by ripe crown over the whole grid (3,)."""
        a = state["ash_a"]
        on = (state["tx"] == list(self.taxa).index("ash"))[..., None] * jnp.stack([jnp.ones_like(a), a, a * a], -1)
        per = self.speaks(state["frac"])[..., None]
        return {"mothers": (seeds[..., None] * on).sum(-2) * per, "fathers": ((could[..., None] * on).sum(-2) * per).reshape(-1, 3).sum(0)}

    def _ash_landing(self, parents, home, dens, area, lay=None):
        """rates.ash_seed_pools of the ash seed landing on each stand; home: seeds a m2 from the wood's own trees, of dens in all."""
        h2, _, pollen, seed = self.cfg.ash_inherit
        t = list(self.taxa).index("ash")
        sums, K = parents["mothers"], None if self.cfg.dispersal == "none" else np.stack([np.asarray(self.K[t])] * 3)
        landed = self.seed_density(sums if lay is None else lay(sums), area, tiled=self.cfg.tiles, K=K)
        landed = landed if lay is None else lay.gather(landed)
        return rates.ash_seed_pools(home[..., t], landed, parents["fathers"], jnp.maximum(dens - home, 0.0)[..., t], h2, pollen, seed)

    def _elements(self, state, p):
        """(h, n, per-taxon params broadcast to elements, taxon-gather function)."""
        if self.cfg.representation == "bins":
            pe = {k: v[:, None] for k, v in p.items()}
            if self.dbh_bins:  # empty classes take the open-grown curve, so face rates read sensible neighbours
                h = jnp.where(state["n"] > 0, state["h"], self._h_ref(pe))
                d = jnp.where(state["n"] > 0, state["d"], self.d_bins) if self.mean_bins else self.d_bins
                pe = pe | {"d0": d - rates.dbh(h, pe["h_max"])}
            else:
                h = jnp.broadcast_to(self.h_bins, state["n"].shape)
            return h, state["n"], pe, lambda d: d[..., None]
        tx = state["tx"]
        pe = {k: v[tx] for k, v in p.items()}
        if "d0" in state:
            pe["d0"] = state["d0"]
        return state["h"], state["n"], pe, lambda d: jnp.take_along_axis(d, tx, -1)

    def _slope(self, pe, L):
        """gS, kG for diameter growth: m/cm and the increment scale."""
        cfg = self.cfg
        tp = "_tp" if cfg.kla_source == "treepars2" else ""
        if cfg.allometry == "fixed":
            return rates.ALLOM_S, pe[f"kg_{cfg.kg_rule}_fixed"]
        light = (1 - L) if cfg.allometry == "light" else 0.0
        return pe["s_min" + tp] + pe["s_e1" + tp] * light, pe[f"kg_{cfg.kg_rule}{tp}"]

    def _h_ref(self, pe):
        """Open-grown height at each diameter class centre: the constant-gS curve from (D_REC, H0)."""
        g_s, _ = self._slope(pe, 1.0)
        span = pe["h_max"] - rates.H0
        return rates.H0 + span * -jnp.expm1(-g_s * (self.d_bins - rates.D_REC) / span)

    def check_params(self, p):
        """Refuse parameters that values built at construction would silently ignore. h_max: r, h_mat and
        ca_coef are bound from it; disp_m: the dispersal kernels; r h_max / 4: the bin substeps (Courant)."""
        p0 = self.params0
        if "h_max" in p and not np.array_equal(np.broadcast_to(np.asarray(p["h_max"]), np.shape(p["h_max"])),
                                               np.broadcast_to(np.asarray(p0["h_max"]), np.shape(p["h_max"]))):
            raise ValueError("h_max is bound into r, h_mat and ca_coef; change it in the library and rebuild")
        if self.cfg.dispersal != "none" and "disp_m" in p and not np.array_equal(
                np.asarray(p["disp_m"]), np.broadcast_to(np.asarray(p0["disp_m"]), np.shape(p["disp_m"]))):
            raise ValueError("disp_m is built into the dispersal kernels; change it in the library and rebuild")
        if self.fixed_h and "r" in p and "h_max" in p:
            g_max = float(np.max(np.asarray(p["r"]) * np.asarray(p["h_max"]) / 4))
            if g_max > self.bin_substeps * self.dh * (1 + 1e-12):
                raise ValueError("r h_max / 4 exceeds the growth the bin substeps were built for; rebuild")

    def live(self, p):
        """p with the derived parameters filled in; a derived one passed in would be ignored, so it is refused."""
        clash = set(self.derived) & set(p)
        if clash:
            raise ValueError(f"{sorted(clash)} derived under this config; set {[self.derived[k][0] for k in sorted(clash)]}")
        return p | {k: f(p) for k, (_, f) in self.derived.items()}

    def _cw(self, x, cls):
        """A per-class array (C,) for the stands' classes: (C,) dense, (S, 1) compact."""
        return x if cls is None else x[cls]

    def _eh(self, ch, inner, cls, *, slots=False):
        """Element draws over (class,) + inner, keyed by the stand's original class."""
        if cls is None:
            return rng.element_hash(ch, (self.C,) + tuple(inner), slots=slots)
        return rng.element_hash_cls(ch, cls, tuple(inner), slots=slots)

    def _eshape(self, n):
        """Shape of the elements within one cell."""
        return n.shape[-3:] if self.cfg.representation == "bins" else n.shape[-2:]

    def _per_taxon(self, state, x):
        """Sum an element quantity to (..., C, T)."""
        if self.cfg.representation == "bins":
            return x.sum(-1)
        oh = jax.nn.one_hot(state["tx"], self.T, dtype=x.dtype)
        return jnp.einsum("...m,...mt->...t", x, oh)

    def _ga1(self, state, h, n, pe, area):
        """Didion et al. 2009 eqs. 2 and 4: the foliage factor per element from the double-sided LAI above each tree,
        with every crown at kA1max (one pass, no ratchet)."""
        la = n * rates.leaf_area(h, pe, pe["fol_a1max"], pe["fol_a2"]) * rates.K_LATT
        light_mid, _ = get("light", "layered_beer_lambert").fn(self._layer_sum(state, h, la, area))
        lai_h = -jnp.log(jnp.maximum(self._light_at(light_mid, h), 1e-30)) / rates.K_LATT
        g = jnp.minimum((lai_h / rates.MAX_LAI) ** 2, 1.0)
        return pe["fol_a1max"] - (pe["fol_a1max"] - pe["fol_a1min"]) * g

    def _gdd(self, f):
        if self.cfg.gdd_scale.startswith("forclim1994"):
            return water.forclim_degree_days(f["tas"], xp=jnp)
        return f["gdd55"] if self.cfg.gdd_scale == "forclim" else f["gdd5"]

    def _layer_sum(self, state, h, la, area):
        if self.fixed_h:
            tau = jnp.einsum("...k,kl->...l", la.sum(-2), self.bin_layer)
        else:  # scatter-add by layer index; a one-hot over layers costs about twice as much
            s = h.shape[: -2 if self.dbh_bins else -1]
            n = int(np.prod(s))
            ix = (rates.layer_of(h).reshape(n, -1) + rates.N_LAYERS * jnp.arange(n)[:, None]).ravel()
            tau = jnp.zeros(n * rates.N_LAYERS, la.dtype).at[ix].add(la.reshape(-1)).reshape(s + (rates.N_LAYERS,))
        return tau / jnp.maximum(area, 1e-9)[..., None]

    def _per_taxon_many(self, state, xs):
        """_per_taxon of each of xs, single trees in one contraction with one one-hot."""
        if self.cfg.representation == "bins" or len(xs) < 2:
            return [self._per_taxon(state, x) for x in xs]
        dt = jnp.result_type(*xs)
        oh = jax.nn.one_hot(state["tx"], self.T, dtype=dt)
        out = jnp.einsum("...mf,...mt->...tf", jnp.stack([jnp.broadcast_to(x, state["tx"].shape).astype(dt) for x in xs], -1), oh)
        return [out[..., i] for i in range(len(xs))]

    def _max_per_taxon(self, state, x):
        if self.cfg.representation == "bins":
            return x.max(-1)
        oh = jax.nn.one_hot(state["tx"], self.T, dtype=x.dtype)
        return (x[..., None] * oh).max(-2)

    def _leaf94(self, h, n, pe, area):
        """Double-sided leaf of one tree, m2, by diameter and optionally stand basal area or stem density."""
        a1 = pe["fol94_a1"]
        if self.cfg.leaf_stem == "forrester2017_stand":
            a1 = a1 * rates.leaf_stand_factor(pe["leaf_ba"], h, n, pe, area)
        elif self.cfg.leaf_stem == "forrester2017_density":
            if self.cfg.leaf_density_full_cm:
                n = n * rates.density_weight(rates.stem_dbh(h, pe), self.cfg.leaf_density_full_cm)
            a1 = a1 * rates.leaf_density_factor(pe["leaf_density"], n, area)
        return rates.leaf_area(h, pe, a1, pe["fol94_a2"])

    def _forclim_leaf(self, state, h, n, pe, area):
        """Leaf per tree for shade, light sharing and cohort ranking.
        Non-ForClim canopies retain the 1994 proxy for ranking."""
        if self.cfg.canopy == "forclim2009":
            return rates.leaf_area(h, pe, self._ga1(state, h, n, pe, area), pe["fol_a2"])
        return self._leaf94(h, n, pe, area)

    def _tau(self, state, h, n, pe, area):
        cfg = self.cfg
        if cfg.canopy == "weald":
            la = n * rates.crown_area(h, pe) * rates.LAI_CROWN * pe["k_ext"]
        elif cfg.canopy.startswith("pretzsch"):
            la = n * rates.crown_projection(h, pe, cfg.canopy[-1]) * rates.LAI_CROWN * pe["k_ext"]
        else:
            la = n * self._forclim_leaf(state, h, n, pe, area) * rates.K_LATT
        return self._layer_sum(state, h, la, area)

    def _light(self, state, tau, lay=None):
        """Per stand: light at the middle of each layer, at the floor, and the share caught (None: all the floor lacks)."""
        own, floor = get("light", "layered_beer_lambert").fn(tau)
        if self.cfg.side_light == "none":
            return own, floor, None
        t = tau @ jnp.asarray(rates.LEAF_SPREAD, tau.dtype)
        share = (state["frac"] if lay is None else lay.area / self.cell_area).astype(tau.dtype)
        full = t if lay is None else lay(t)
        mid, floor, caught = rates.swap_light(full, share, self.treeless.astype(tau.dtype), self.cfg.patch_m2 ** 0.5, self._near,
                                              self.cfg.side_b, self.cfg.side_ground)
        if lay is not None:
            mid, floor, caught = (lay.gather(a) for a in (mid, floor, caught))
        alone, _ = get("light", "layered_beer_lambert").fn(t)
        return own * mid / jnp.maximum(alone, 1e-30), floor, caught

    def _near(self, x):
        """x (..., C) summed over C and each cell's eight neighbours, across tiles; none beyond a closed edge. Gives (..., 1)."""
        x = x.sum(-1)
        if self.cfg.tiles:
            x = untile(x, *self.cfg.tiles, axis=x.ndim - 3)
        ny, nx = x.shape[-2:]
        pad = jnp.pad(x, [(0, 0)] * (x.ndim - 2) + [(1, 1), (1, 1)], mode="wrap" if self.cfg.edges == "wrapped" else "constant")
        out = sum(pad[..., 1 + dy:1 + dy + ny, 1 + dx:1 + dx + nx] for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx)
        if self.cfg.tiles:
            out = tile(out, *self.cfg.tiles, axis=out.ndim - 2)
        return out[..., None]

    def _spot_light(self, state, L):
        """Each tree's own light, from its stand's at its height (light_spots)."""
        if "spot" not in state:
            return L
        g = jnp.interp(state["spot"], *self._spots[:2])
        return rates.spot_light(L, g, self.cfg.light_spots).astype(L.dtype)

    def _door(self, floor, p):
        """Share of each kind's young (..., C, T) the floor's light lets in; over the spots, where the floor has them."""
        bar = rates.est_threshold(p)
        if self.cfg.light_spots <= 0:
            return rates.light_response(floor[..., None], bar)
        x = rates.spot_light(floor[..., None, None], self._spots[3][:, None], self.cfg.light_spots)
        return rates.light_response(x, bar).mean(-2).astype(floor.dtype)

    def _enter_spots(self, tx, floor, p, u):
        """A new tree's spot (..., C, M), drawn among the spots by what each lets in of its kind; any spot where none lets it in."""
        z, g = self._spots[2:]
        bar = rates.est_threshold(p)
        door = lambda gj: rates.light_response(rates.spot_light(floor[..., None], gj, self.cfg.light_spots), bar)  # noqa: E731
        tot = door(g[:, None].reshape((-1,) + (1,) * (floor.ndim + 1))).sum(0)
        of = lambda a: jnp.take_along_axis(jnp.broadcast_to(a, floor.shape + (self.T,)), tx, -1)  # noqa: E731
        none = tot <= 0
        want = u * of(jnp.where(none, float(len(z)), tot))

        def pick(carry, zg):
            cum, got = carry
            new = cum + jnp.where(none, 1.0, door(zg[1]))
            hit = (want >= of(cum)) & (want < of(new))
            return (new, jnp.where(hit, zg[0], got)), None
        (_, got), _ = jax.lax.scan(pick, (jnp.zeros_like(tot), jnp.full(u.shape, z[-1], tot.dtype)), (z, g))
        return got

    def _light_at(self, light_mid, h):
        if self.fixed_h:
            return light_mid[..., self.bin_layer_idx][..., None, :]
        if self.dbh_bins:
            s = h.shape
            return jnp.take_along_axis(light_mid, rates.layer_of(h).reshape(s[:-2] + (-1,)), -1).reshape(s)
        return jnp.take_along_axis(light_mid, rates.layer_of(h), -1)

    def _take(self, n, p, h):
        """Whole stems taken from n at probability p: rounded mean or a binomial draw."""
        if self.cfg.draws == "binomial":
            return rng.binomial(n, p, h)
        return jnp.minimum(rng.sround(n * p, h), n)

    # ---- edits from outside the step -------------------------------------------------------------

    def clear(self, state, share, tmask, gcell, seed, year, heights=None):
        """Remove a share (..., C) of stems of the taxa in tmask (T,), only those with height in
        [lo, hi) if heights = (lo, hi) (bins: by bin height). Whole stems are taken by the configured
        draws; trees are whole slots. Returns (state, removed (..., C, T))."""
        n = state["n"]
        before = self._per_taxon(state, n)
        h = rng.element_hash(rng.cell_hash(gcell, seed, year, P_EDIT), n.shape[gcell.ndim:])
        if heights is not None:
            hh = self.h_bins if self.fixed_h else state["h"]
            reach = ((hh >= heights[0]) & (hh < heights[1])).astype(n.dtype)
        if self.cfg.representation == "bins":
            sh = jnp.broadcast_to(share[..., None, None] * tmask[:, None], n.shape)
            if heights is not None:
                sh = sh * reach
            n = n - (self._take(n, sh, h) if self.cfg.number == "whole" else n * sh)
            slow = jnp.where((n > 0)[..., None], state["slow"], 0.0)
            new = state | {"n": n, "slow": slow}
        else:
            sh = share[..., None] * tmask[state["tx"]]
            if heights is not None:
                sh = sh * reach
            gone = rng.uniform(h) < sh
            new = state | {"n": jnp.where(gone, 0.0, n), "h": jnp.where(gone, 0.0, state["h"]),
                           "slow": jnp.where(gone, 0.0, state["slow"])}
            if "d0" in state:
                new = new | {"d0": jnp.where(gone, 0.0, state["d0"])}
        return new, before - self._per_taxon(new, new["n"])

    def _wood_volume(self, state, gone, h, pe):
        """Fresh stem m³ per stand, taxon and diameter class before slots are cleared or bins move."""
        d = rates.stem_dbh(h, pe)
        v = gone * rates.STEM_FORM * rates.basal_area(h, pe) * h
        size = sum(d >= edge for edge in rates.WOOD_EDGES)
        return jnp.stack([self._per_taxon(state, v * (size == i)) for i in range(len(rates.WOOD_EDGES) + 1)], -1)

    def _age_wood(self, state):
        """Rot each pool in place, then move the surviving fallen share. New deaths enter afterwards."""
        s, lying_loss, fall = self.wood_losses
        up, down = state["standing"], state["lying"]
        left = up * (1 - s)
        return state | {"standing": left * (1 - fall), "lying": down * (1 - lying_loss) + left * fall,
                        "decayed": state["decayed"] + up * s + down * lying_loss}

    def _move_wood(self, state, frac_new):
        """Wood follows the ground, pooled over losses and shared over gains, in cell totals before patch scaling."""
        old = state["frac"]
        loss, gain = jnp.maximum(old - frac_new, 0), jnp.maximum(frac_new - old, 0)
        share = loss / jnp.where(old > 0, old, 1)
        total = gain.sum(-1, keepdims=True)
        to = gain / jnp.where(total > 0, total, 1)
        scale = self.speaks(frac_new)
        moved = {}
        for key in ("standing", "lying", "decayed"):
            v = state[key] * self.speaks(old)[..., None, None]
            pool = (v * share[..., None, None]).sum(-3, keepdims=True)
            new = v * (1 - share[..., None, None]) + pool * to[..., None, None]
            moved[key] = new / jnp.where(scale > 0, scale, 1)[..., None, None]
        return state | moved

    def _burn(self, state, burned, kw, p, gcell, seed, year, cls=None):
        """Fire at the start of a year: each stem dies with burned share (..., C) x its chance at intensity kw
        (...,), whole stems by the configured draws. All-zero fields leave every bit unchanged. Returns (state,
        stems killed (..., C, T))."""
        h, n, pe, _ = self._elements(state, p)
        bins = self.cfg.representation == "bins"
        tail = (None, None) if bins else (None,)
        kwe = kw[(Ellipsis, None) + tail]
        pk = burned[(Ellipsis,) + tail] * rates.fire_death(h, pe, kwe, self.cfg.fire_curve)
        hh = self._eh(rng.cell_hash(gcell, seed, year, P_FIRE), self._eshape(n)[1:], cls, slots=True)
        if bins:
            gone = self._take(n, pk, hh) if self.cfg.number == "whole" else n * pk
            left = n - gone
            new = state | {"n": left, "slow": jnp.where((left > 0)[..., None], state["slow"], 0.0)}
        else:
            dead = (rng.uniform(hh) < pk) & (n > 0)
            gone = jnp.where(dead, n, 0.0)
            new = state | {"n": jnp.where(dead, 0.0, n), "h": jnp.where(dead, 0.0, state["h"]),
                           "slow": jnp.where(dead, 0.0, state["slow"])}
            if "d0" in state:
                new = new | {"d0": jnp.where(dead, 0.0, state["d0"])}
        if self.cfg.ground_layer != "off":
            new = new | ground_layer.burn(new, burned, self.gl)
        if self.cfg.dead_wood:
            new = new | {"standing": state["standing"] + self._wood_volume(state, gone, h, pe)}
        return new, self._per_taxon(state, gone)

    def _blow(self, state, gust, gust_50, p, gcell, seed, year, cls=None, f=None):
        """The year's strongest gust per stand (..., C) or cell (...): each stem falls with the storm rule. Returns
        (state, stems felled (..., C, T))."""
        f = f or {}
        h, n, pe, _ = self._elements(state, p)
        bins = self.cfg.representation == "bins"
        tail = (None, None) if bins else (None,)
        shape = state["frac"].shape
        stand = lambda x: jnp.broadcast_to(x[..., None] if x.ndim == len(shape) - 1 else x, shape)[(Ellipsis,) + tail]  # noqa: E731
        g50 = None if gust_50 is None else stand(jnp.asarray(gust_50))
        if self.cfg.gales:
            z = None
            if self.cfg.storm_spread > 0:
                hz = self._eh(rng.cell_hash(gcell, seed, year, P_SPREAD), (), cls)
                z = _normal(rng.uniform(hz))[(Ellipsis,) + tail]
            fall = lambda f: self._gales(state, h, n, pe, stand(jnp.asarray(gust)), f, stand, z)  # noqa: E731
        elif self.cfg.storm_rule == "lift":
            def fall(f):
                soil = jnp.asarray(f["creg_soil"]) if "creg_soil" in f else 1.0  # wold's soil group factor, rates.CREG_SOIL
                return rates.storm_fall_lift(h, stand(jnp.asarray(gust)), creg=pe["creg"] * (stand(soil) if jnp.ndim(soil) else soil))
        else:
            if "gleyed" in f:
                raise ValueError(f"storm_rule {self.cfg.storm_rule!r} knows no anchorage, so gleyed ground means nothing to it; use 'gales' or 'lift'")
            fall = lambda f: rates.storm_fall(h, stand(jnp.asarray(gust)), g50, self.cfg.storm_adapt)  # noqa: E731
        pk = fall(f)
        if "gleyed" in f:  # stems are spread evenly over a stand, so that share of them stands on the gley
            wet = stand(jnp.asarray(f["gleyed"]))
            pk = (1 - wet) * pk + wet * fall(f | {"creg_soil": jnp.full(shape, rates.CREG_SOIL["B"], pk.dtype)})
        hh = self._eh(rng.cell_hash(gcell, seed, year, P_STORM), self._eshape(n)[1:], cls, slots=True)
        if bins:
            gone = self._take(n, pk, hh) if self.cfg.number == "whole" else n * pk
            left = n - gone
            new = state | {"n": left, "slow": jnp.where((left > 0)[..., None], state["slow"], 0.0)}
        else:
            dead = (rng.uniform(hh) < pk) & (n > 0)
            gone = jnp.where(dead, n, 0.0)
            new = state | {"n": jnp.where(dead, 0.0, n), "h": jnp.where(dead, 0.0, state["h"]),
                           "slow": jnp.where(dead, 0.0, state["slow"])}
            if "d0" in state:
                new = new | {"d0": jnp.where(dead, 0.0, state["d0"])}
        if self.cfg.dead_wood:
            new = new | {"lying": state["lying"] + self._wood_volume(state, gone, h, pe)}
        return new, self._per_taxon(state, gone)

    def _canopy(self, h, n):
        """Per stand (..., C): mean height and stem count of the canopy layer (stems at least half the tallest)."""
        axes = (-2, -1) if self.cfg.representation == "bins" else (-1,)
        live = n > 0
        # a slot counting for under a tenth of a tree (a far founder, weighted) is not the wood's top
        top = jnp.max(jnp.where(n >= (SLIVER if self.cfg.representation == "individuals" else 0.0) * live, jnp.where(live, h, 0.0), 0.0), axis=axes, keepdims=True)
        w = n * (live & (h >= 0.5 * top))
        k = w.sum(axes)
        return (w * h).sum(axes) / jnp.maximum(k, 1e-9), k

    def _gales(self, state, h, n, pe, gust, f, stand, z=None):
        """Chance each stem falls: ForestGALES' moment, the lesser of its canopy share and open drag on its crown, in the
        wind left by shelter under the taller of its own canopy and the neighbouring cells', against Nicoll's anchorage."""
        top, k = self._canopy(h, n)
        nb = jnp.maximum(top, f["h_nb"]) if "h_nb" in f else top
        nb = stand(nb)
        spacing = stand(jnp.sqrt(jnp.maximum(self.stand_area(state["frac"]), 1.0) / jnp.maximum(k, 1.0)))
        soil = stand(jnp.asarray(f["creg_soil"])) if "creg_soil" in f else 1.0
        sp = self.cfg.storm_spread

        def per_tree(h, spacing, nb, gust, soil, z, pe):
            hs = jnp.maximum(h, rates.GALES_H_MIN)
            b = 2 * jnp.sqrt(rates.crown_area(hs, pe) / jnp.pi)
            depth = rates.CROWN_FRAC * hs
            g = gust * rates.shelter(hs, nb)
            drag = pe["drag_scale"] if self.cfg.storm_rule in ("gales_winter", "gales_pulse_winter") else 1.0
            curve = (pe["drag_c"], pe["drag_n"]) if "spruce" in self.taxa else "pine"
            dbh = rates.stem_dbh(hs, pe)
            if self.cfg.storm_rule == "gales_edge":
                anchor = jnp.where(pe["edge_pine"] > 0, rates.PINE_PULL * hs * dbh**2 * rates.PINE_HOLD,
                                   rates.anchorage(hs, dbh, pe["creg"] * rates.CREG_REF)) * soil
                cap = rates.open_moment(hs, b, depth, g, curve)
                loads = rates.edge_loads(hs, spacing, jnp.minimum(b, spacing), depth, g / rates.GUST_MEAN,
                                         cap, curve, anchor)
                if z is None:
                    return rates.edge_fall(*loads, 0., rates.GALES_SIGMA)
                return rates.edge_fall(*loads, sp * z, jnp.sqrt(rates.GALES_SIGMA**2 - sp**2))
            roots = self.cfg.storm_rule == "gales_roots"
            m = jnp.minimum(
                rates.stand_moment(hs, spacing, jnp.minimum(b, spacing), depth, g / rates.GUST_MEAN, curve,
                                   drag_scale=drag, interior=self.cfg.storm_rule == "gales_interior",
                                   sway=(dbh, pe["sway_conifer"] > 0) if roots else None,
                                   period=rates.PULSE_PERIOD if self.cfg.storm_rule in ("gales_pulse", "gales_pulse_winter") else None),
                rates.open_moment(hs, b, depth, g, curve, drag_scale=drag),
            )
            anchor = rates.anchorage(hs, dbh, pe["creg"] * rates.CREG_REF * soil)
            if roots:
                anchor = anchor * pe["root_hold"]
            if z is None:
                return rates.gales_fall(m, anchor)
            tree = jnp.sqrt(rates.GALES_SIGMA**2 - sp**2)
            return jax.scipy.stats.norm.cdf((jnp.log(m / anchor) + sp * z) / tree)

        fall = self._on_live(per_tree, n, (h, spacing, nb, gust, soil, z, pe))
        return jnp.where((h >= rates.GALES_H_MIN) & (n > 0), fall, 0.0)

    def _on_live(self, fn, n, args):
        """fn of per-slot arrays (args broadcast to n's shape, keeping any trailing axes), worked on the live slots
        alone where cfg.live_pool holds them all, else on every slot. Elementwise, so the live slots' values are the
        same either way."""
        share = self.cfg.live_pool
        if share is None or self.cfg.representation != "individuals":
            return fn(*args)
        size = n.size
        cap = min(size, -(-int(size * share) // 1024) * 1024)
        live = (n > 0).reshape(-1)
        idx = jnp.nonzero(live, size=cap, fill_value=size)[0]

        def full(a):
            if a is None:
                return None
            a = jnp.asarray(a)
            tail = a.shape[n.ndim:] if a.ndim > n.ndim else ()
            return jnp.broadcast_to(a, n.shape + tail)

        def pooled(_):
            def take(a):
                if a is None:
                    return None
                a = full(jnp.asarray(a, n.dtype))
                return a.reshape((size,) + a.shape[n.ndim:]).at[idx].get(mode="fill", fill_value=1)

            out = fn(*jax.tree.map(take, args, is_leaf=lambda a: a is None))
            return jnp.zeros(size, out.dtype).at[idx].set(out, mode="drop").reshape(n.shape)

        return jax.lax.cond(live.sum() <= cap, pooled, lambda _: fn(*jax.tree.map(full, args, is_leaf=lambda a: a is None)), None)

    def neighbour_canopy(self, state, p, lay=None):
        """Mean canopy height of each cell's eight neighbours, edges repeated, across tiles as on the plain grid.
        Dense state gives (..., ny, nx, 1) or tiled (..., tiles, th, tw, 1); a compact state with its Layout gives (S, 1)."""
        h, n, _, _ = self._elements(state, p)
        top, _ = self._canopy(h, n)
        w = state["frac"] if lay is None else lay.area
        if lay is not None:
            top = lay(top)
        cell = (top * w).sum(-1) / jnp.maximum(w.sum(-1), 1e-9)
        if self.cfg.tiles:
            cell = untile(cell, *self.cfg.tiles, axis=cell.ndim - 3)
        pad = jnp.pad(cell, [(0, 0)] * (cell.ndim - 2) + [(1, 1), (1, 1)], mode="edge")
        ny, nx = cell.shape[-2:]
        tot = sum(pad[..., 1 + dy:1 + dy + ny, 1 + dx:1 + dx + nx] for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx)
        nb = tot / 8.0
        if self.cfg.tiles:
            nb = tile(nb, *self.cfg.tiles, axis=nb.ndim - 2)
        nb = nb[..., None]
        return nb if lay is None else lay.gather(jnp.broadcast_to(nb, w.shape))

    def blow(self, state, gust, gust_50, p, gcell, seed, year, gleyed=None):
        """A storm between years (dense state): the rule and draws of disturbance="storm", with neighbour shelter."""
        p = self.live(p)
        f = {"h_nb": self.neighbour_canopy(state, p)} if self.cfg.gales else {}
        return self._blow(state, gust, gust_50, p, gcell, seed, year, f=f if gleyed is None else f | {"gleyed": gleyed})

    def burn(self, state, burned, kw, p, gcell, seed, year):
        """A fire lit between years (dense state): the same curve and draws as the field."""
        return self._burn(state, burned, kw, self.live(p), gcell, seed, year)

    def set_ground(self, state, live, dead):
        """Closing live and dead per cell and kind (..., K), kg DM/ha of cell, the truth after grazing."""
        return state | ground_layer.set_closing(state, live, dead, state["frac"])

    def below(self, state, height, p):
        """Stems, crown cover and leaf area (per m2 of stand) of the stems shorter than height,
        (..., C, T) each."""
        h, n, pe, _ = self._elements(state, self.live(p))
        m = n * (h < height)
        ca = m * rates.crown_area(h, pe)
        area = jnp.maximum(self.stand_area(state["frac"]), 1e-9)[..., None]
        ca_t = self._per_taxon(state, ca)
        return {"stems": self._per_taxon(state, m), "crown_cover": ca_t / area,
                "leaf_area": ca_t * rates.LAI_CROWN / area}

    def stand_area(self, frac):
        """m2 the trees of each stand grow on: its ground, or a patch that speaks for it."""
        if self.cfg.patch_m2 is None:
            return frac * self.cell_area
        return jnp.where(frac > 0, self.cfg.patch_m2, 0.0)

    def speaks(self, frac):
        """Ground a stand's trees stand for over the ground they grow on (1 without patches)."""
        if self.cfg.patch_m2 is None:
            return jnp.ones_like(frac)
        return frac * self.cell_area / self.cfg.patch_m2

    def plant(self, state, taxon: int, stems, height: float, dbh: float | None = None, gcell=None, seed=0, year=0):
        """Add stems (..., C) of one taxon at one height; none on treeless classes or classes with no
        area. Bins: into the height's bin, at 0 slow years. Individuals:
        whole stems into free slots, slow 0; stems beyond the free slots are not planted. dbh (cm,
        individuals only): the stems keep it, the excess over the allometric dbh held in d0.
        Returns (state, added (..., C, T))."""
        ok = (1 - self.treeless) * (state["frac"] > 0)
        stems = stems * ok
        before = self._per_taxon(state, state["n"])
        if dbh is not None and self.fixed_h:
            raise ValueError("a planted dbh needs individuals or diameter classes")
        if self.dbh_bins:
            with jax.ensure_compile_time_eval():  # a plain number, also when the planting is compiled
                d = float(rates.dbh(jnp.asarray(height), self.params0["h_max"][taxon])) if dbh is None else float(dbh)
            if self.mean_bins:
                k = int(np.clip(np.searchsorted(self.d_edges[taxon], d, side="right") - 1, 0, self.cfg.n_bins - 1))
            else:
                k = int(np.clip(np.searchsorted(np.asarray(self.d_bins) + self.dx / 2, d), 0, self.cfg.n_bins - 1))
            add = stems[..., None, None] * jax.nn.one_hot(taxon, self.T)[:, None] * jax.nn.one_hot(k, self.cfg.n_bins)
            if self.cfg.number == "whole":
                add = jnp.floor(add)
            tot = state["n"] + add
            h = jnp.where(tot > 0, (state["n"] * state["h"] + add * height) / jnp.where(tot > 0, tot, 1.0), 0.0)
            new = state | {"n": tot, "h": h, "slow": mix(state["n"], state["slow"], add, fresh(add))}
            new = new | _joined(new, state["n"])
            if self.mean_bins:
                d2 = (state["n"] * state["d"] ** 2 + add * d ** 2) / jnp.where(tot > 0, tot, 1.0)
                new = new | {"d": jnp.where(tot > 0, jnp.sqrt(d2), 0.0)}
        elif self.cfg.representation == "bins":
            k = int(np.clip(np.searchsorted(np.asarray(self.h_bins) + self.dh / 2, height), 0, self.cfg.n_bins - 1))
            add = stems[..., None, None] * jax.nn.one_hot(taxon, self.T)[:, None] * jax.nn.one_hot(k, self.cfg.n_bins)
            if self.cfg.number == "whole":
                add = jnp.floor(add)
            new = state | {"n": state["n"] + add, "slow": mix(state["n"], state["slow"], add, fresh(add))}
            new = new | _joined(new, state["n"])
        else:
            rec = jnp.floor(stems)[..., None] * jax.nn.one_hot(taxon, self.T)
            if self.cfg.cohort_sizes > 0:  # all the cell's stems as one cohort in one slot
                units = (rec >= 1).astype(rec.dtype)
                state = self._merge(state, self.params0, units.sum(-1))
                new, _ = self._place(state, units)
                put = (new["n"] > 0) & (state["n"] <= 0)
                new = new | {"n": jnp.where(put, jnp.floor(stems)[..., None], new["n"])}
            else:
                new, _ = self._place(state, rec)
                put = (new["n"] > 0) & (state["n"] <= 0)
            new = new | {"h": jnp.where(put, height, new["h"])}
            new = new | {k: jnp.where(put, 0, new[k]).astype(new[k].dtype) for k in ("dd_bar", "dd_bar5", "dd_n") if k in new}
            if dbh is not None or "d0" in new:
                h_max = self.params0["h_max"][taxon]
                if dbh is not None and float(dbh) < 0:
                    raise ValueError("a planted dbh is a size, not below 0 cm")
                if dbh is None:  # at the recruits' height a planted stem has their width (D_REC), as _place gives a recruit
                    d0 = self._d0_rec if float(height) == rates.H0 else 0.0
                else:
                    d0 = float(dbh) - float(rates.dbh(jnp.asarray(height), h_max))  # slender stems below 0
                new = new | {"d0": jnp.where(put, d0, new.get("d0", jnp.zeros_like(new["h"])))}
            if "spot" in new:  # planted trees stand anywhere, whatever the light there
                lead = new["n"].shape[:-2]
                gc = jnp.arange(int(np.prod(lead)), dtype=jnp.uint32).reshape(lead) if gcell is None else jnp.asarray(gcell)
                ch = rng.cell_hash(rng.cell_hash(gc, seed, year, P_SPOT), taxon, 0, P_SPOT)
                new = new | {"spot": jnp.where(put, _normal(rng.uniform(rng.element_hash(ch, new["n"].shape[-2:]))), new["spot"])}
            if "vig" in new:  # planted trees draw their vigour as recruits do, by cell, stand and slot
                lead = new["n"].shape[:-2]
                gc = jnp.arange(int(np.prod(lead)), dtype=jnp.uint32).reshape(lead) if gcell is None else jnp.asarray(gcell)
                ch = rng.cell_hash(rng.cell_hash(gc, seed, year, P_VIGOUR), taxon, 0, P_VIGOUR)
                new = new | {"vig": jnp.where(put, _normal(rng.uniform(rng.element_hash(ch, new["n"].shape[-2:]))), new["vig"])}
            if "tol" in new:
                lead = new["n"].shape[:-2]
                gc = jnp.arange(int(np.prod(lead)), dtype=jnp.uint32).reshape(lead) if gcell is None else jnp.asarray(gcell)
                ch = rng.cell_hash(rng.cell_hash(gc, seed, year, P_TOLERANT), taxon, 0, P_TOLERANT)
                new = new | {"tol": jnp.where(put, rng.uniform(rng.element_hash(ch, new["n"].shape[-2:])), new["tol"]).astype(new["tol"].dtype)}
                if "ash_a" in new:
                    v = rng.uniform(rng.element_hash(rng.cell_hash(ch, seed, year, P_ASH_PASSED), new["n"].shape[-2:]))
                    a = self.cfg.ash_inherit[0] ** 0.5 * _normal(v) * (self.taxa[taxon] == "ash")
                    new = new | {"ash_a": jnp.where(put, a, new["ash_a"]).astype(new["ash_a"].dtype)}
        return new, self._per_taxon(new, new["n"]) - before

    # ---- class change ----------------------------------------------------------------------------

    def transfer(self, state, frac_new, gcell, seed, year):
        """Bins: stems move with the ground that changes class; densities hold. Single trees: each patch speaks for its class's
        ground, so ground that changes class takes the new class's trees per m2 and the old class's leave the tally."""
        f_old, f_new = state["frac"], frac_new
        if self.cfg.dead_wood:
            state = self._move_wood(state, frac_new)
        if self.cfg.representation != "bins":
            return state | {"frac": f_new}
        n = state["n"]
        whole = self.cfg.number == "whole"
        loss = jnp.maximum(f_old - f_new, 0.0)
        gain = jnp.maximum(f_new - f_old, 0.0)
        share = jnp.where(f_old > 0, loss / jnp.where(f_old > 0, f_old, 1.0), 0.0)
        hsh = rng.element_hash(rng.cell_hash(gcell, seed, year, P_TRANSFER), n.shape[-3:])
        sh = jnp.broadcast_to(share[..., None, None], n.shape)
        moved = self._take(n, sh, hsh) if whole else n * sh
        pool = moved.sum(-3)  # (..., T, K)
        sl, ks = _ride(state, state["slow"])
        fr = jnp.concatenate([fresh(pool), jnp.zeros(pool.shape + (len(ks),), pool.dtype)], -1)
        pool_s = mix(pool, (moved[..., None] * sl).sum(-4) / jnp.where(pool > 0, pool, 1.0)[..., None], jnp.zeros_like(pool), fr)
        n = n - moved
        remaining, rem_area = pool, gain.sum(-1)
        gives = []
        h2 = rng.element_hash(rng.cell_hash(gcell, seed, year, P_TRANSFER + 100), n.shape[-3:])
        for c in range(self.C):
            share_c = jnp.where(rem_area > 0, gain[..., c] / jnp.where(rem_area > 0, rem_area, 1.0), 0.0)
            share_c = jnp.clip(share_c, 0, 1)[..., None, None]
            sc = jnp.broadcast_to(share_c, remaining.shape)
            give = self._take(remaining, sc, h2[..., c, :, :]) if whole else remaining * sc
            gives.append(give)
            remaining = remaining - give
            rem_area = rem_area - gain[..., c]
        give = jnp.stack(gives, -3)
        top = jax.nn.one_hot(jnp.argmax(gain, -1), self.C, dtype=n.dtype)[..., :, None, None]
        arrive = give + top * remaining[..., None, :, :]
        slow = mix(n, jnp.where((n > 0)[..., None], sl, 0.0), arrive,
                   jnp.broadcast_to(pool_s[..., None, :, :, :], arrive.shape + (sl.shape[-1],)))
        new = state | {"n": n + arrive, "frac": f_new, "slow": slow}
        new = new | _land(new, slow, ks)
        if self.dbh_bins:  # arrivals bring the pool's mean height per taxon and class
            ph = (moved * state["h"]).sum(-3) / jnp.where(pool > 0, pool, 1.0)
            tot = n + arrive
            h = (n * state["h"] + arrive * ph[..., None, :, :]) / jnp.where(tot > 0, tot, 1.0)
            new = new | {"h": jnp.where(tot > 0, h, 0.0)}
            if self.mean_bins:
                pd2 = (moved * state["d"] ** 2).sum(-3) / jnp.where(pool > 0, pool, 1.0)
                d2 = (n * state["d"] ** 2 + arrive * pd2[..., None, :, :]) / jnp.where(tot > 0, tot, 1.0)
                new = new | {"d": jnp.where(tot > 0, jnp.sqrt(d2), 0.0)}
        return new

    # ---- one year --------------------------------------------------------------------------------

    def _env(self, f, state, tau_total, p, cls=None):
        """Driver inputs broadcast to (..., C, T)."""
        cell = lambda x: x[..., None, None]  # noqa: E731
        if self.cfg.drivers == "degree_day_soil_water":
            depth = f["soil_depth"]
            di = self.cfg.drought_index
            stores = di != "forclim" or self.cfg.est_gate == "top_fraction"
            if not stores:
                w1 = w2 = None
            elif self.cfg.water == "tracked":
                demand = 0.4 + 0.6 * (1 - jnp.exp(-tau_total))
                w1, w2 = water.two_layer(f["pr"][..., None, :], f["pet"][..., None, :], depth, demand, xp=jnp)
            else:
                w1, w2 = f["swc_top"], f["swc_sub"]
            if stores:
                args = (w1[..., None, :], w2[..., None, :], depth[..., None], p["root_depth"],
                        f["tas"][..., None, None, :], f["pet"][..., None, None, :], f["pr"][..., None, None, :])
            if di == "supply_pet":
                swi = water.soil_water_index(*args, xp=jnp)
            elif di == "annual_supply":
                swi = water.annual_supply_index(*args, xp=jnp)
            elif di == "forclim":
                tracked = self.cfg.water == "tracked"
                if tracked and "tracked_aet_pet_tm" in f:
                    tm = f["tracked_aet_pet_tm"]
                elif "aet_pet_tm" in f:
                    if tracked and self.cfg.forclim_draw != "forclim":
                        raise ValueError(
                            f"Tracked water with forclim_draw={self.cfg.forclim_draw!r} requires "
                            "tracked_aet_pet_tm. Use forclim_draw='forclim' to keep the ground's aet_pet_tm."
                        )
                    tm = f["aet_pet_tm"]
                else:  # No ground index. Only this year's weather is available.
                    two = [x[..., None, None, :] for x in (f["pr"], f["pet"], f["tas"])]
                    tm = water.forclim_bucket(
                        *two, water.AWC_PER_M * depth, years=1, xp=jnp, melt=self.cfg.melt, draw=self.cfg.forclim_draw
                    )
                swi = jnp.broadcast_to(tm[..., None], depth.shape + (self.T,))
            else:
                raise ValueError(f"unknown drought_index {di!r}")
            out = {}
            if self.cfg.est_gate == "top_fraction":
                top = water.top_fraction(w1, depth[..., None], f["tas"][..., None, :], xp=jnp)
                out["moisture_est"] = top[..., None]
            return out | {
                **self._climate(f, cell, self.cfg.warm_limit),
                "gdd5": cell(self._gdd(f)),
                "moisture": swi,
                "wetness": self._wetness(f, cls),
                "flood_days": f.get("flood_days", jnp.zeros_like(depth))[..., None],
                "base_status": f.get("base_status", jnp.full_like(depth, 0.5))[..., None],
            }
        if self.cfg.water == "tracked":
            lai = tau_total  # optical depth as a canopy proxy for demand
            demand = 0.4 + 0.6 * (1 - jnp.exp(-lai))
            moisture = bucket_moisture(f["pr"], f["pet"], f["awc"], demand)[..., None]
        else:
            moisture = cell(f["moisture"])
        return {
            **self._climate(f, cell, self.cfg.warm_limit),
            "gdd5": cell(f["gdd5"]),
            "moisture": moisture,
            "wetness": self._wetness(f, cls),
        }

    @staticmethod
    def _climate(f, cell, warm_limit=False):
        """Cold and warm limits' temperatures: the running means the runner adds under climate="yearly", else the year."""
        out = {"t_cold": cell(f["t_cold20"] if "t_cold20" in f else f["t_cold"]), "t_warm": cell(f["t_warm"])}
        if warm_limit:  # ForClim's uWiT is the year's coldest winter month, so the year, not a running mean
            out["t_cold_year"] = cell(f["t_cold"])
        if "t_warm20" in f:
            out["t_warm_seed"] = cell(f["t_warm20"])
        if "tx_flower" in f:
            out["tx_flower"] = cell(f["tx_flower"])
        return out

    def _wet_gate(self, wd, fd, p, dtype):
        cfg = self.cfg
        args = (cfg.wet_depth, p, cfg.wet_ramp, cfg.wet_days, cfg.flood_entry)
        over, beyond = rates.wet_stress(wd, fd, *args)
        gate = ((over <= 1) | (not cfg.wet_seedlings)).astype(dtype)
        return gate, beyond

    def _wet(self, f, p, cls, full, dtype, drv, base=None):
        stand = full[:-1]  # the stands' shape, as state["frac"]
        wd = f.get("water_depth")
        wd = jnp.full(stand + (12,), 99.0) if wd is None else jnp.broadcast_to(wd, stand + (12,))
        fd = jnp.broadcast_to(f.get("flood_days", jnp.zeros(stand)), stand)
        gate, beyond = self._wet_gate(wd, fd, p, dtype)
        hz = (rates.WET_HAZARD * beyond * self.cfg.wet_adults).astype(dtype)
        out = {"est_ok": drv["est_ok"] * gate, "f_flood": jnp.ones(full, dtype),
               "flood_hazard": hz, "_wet_gate": gate, "_wet_hazard_raw": hz}
        if self.cfg.wet_growth == "sourced":
            g = rates.wet_growth(wd, self.cfg.wet_depth, p)
            out["f_wet"] = jnp.where(jnp.isnan(g), drv["f_wet"], g).astype(dtype)
        if self.cfg.wet_slope is not None:
            out = out | self._wet_slope(wd, fd, p, full, dtype, drv, out, base)
        return out

    def _wet_slope(self, wd, fd, p, full, dtype, drv, today, base):
        """Pine and birch by depth of water (and, at the kind end, every kind but alder by pine's fed curve): growth by the
        season's mean, young thinned at entry by late-summer water, grown trees dying only at the surface; flood days as today."""
        end, names = self.cfg.wet_slope, list(self.taxa)
        mean_entry = end in ("hard_mean", "hard_shared")
        if mean_entry or end == "planted":
            end = "hard"
        a, b = rates.WET_SEASON
        d_season = rates.wet_capped(wd, range(a, b)).mean(-1)[..., None]  # (..., 1)
        d_late = rates.wet_capped(wd, (6, 7)).min(-1)[..., None]  # the wetter of July and August
        d_mayoct = rates.wet_capped(wd, range(4, 10)).mean(-1)[..., None]
        if base is None:
            poor = jnp.zeros(full[:-1] + (1,), bool)
        else:
            base = jnp.asarray(base)
            poor = jnp.broadcast_to(base if base.ndim == len(full) else base[..., None], full[:-1] + (1,)) <= rates.VERY_POOR_BASE
        q = self.cfg.wet_slope_guess
        fed = q if self.cfg.wet_slope_guess_fed is None else self.cfg.wet_slope_guess_fed
        curve = lambda key, q=q: rates.WET_SLOPE_GROWTH[key] if q is None else (min(rates.WET_SLOPE_GROWTH[key][0], q), q, q, rates.WET_SLOPE_GROWTH[key][3])  # noqa: E731
        fed_g = rates.wet_slope_growth(d_season, curve(("pine", "fed"), fed))
        pine_g = jnp.where(poor, rates.wet_slope_growth(d_season, curve(("pine", "poor"))), fed_g)
        birch_g = rates.wet_slope_growth(d_season, curve(("birch", end)))
        if fed != q:
            birch_g = jnp.where(poor, birch_g, rates.wet_slope_growth(d_season, curve(("birch", end), fed)))
        if self.cfg.wet_slope == "planted":
            pine_e = rates.wet_slope_entry(d_mayoct, rates.PLANTED_ENTRY["pine"])
            birch_e = rates.wet_slope_entry(d_mayoct, rates.PLANTED_ENTRY["birch"])
        else:
            pine_e = rates.wet_slope_entry(d_late, rates.WET_SLOPE_ENTRY["kind"]) if end == "kind" else rates.wet_slope_entry(d_mayoct, rates.WET_SLOPE_ENTRY["hard"])
            birch_e = pine_e if self.cfg.wet_slope in ("kind", "hard_shared") else rates.wet_slope_entry(
                d_mayoct if mean_entry else d_late, rates.WET_SLOPE_ENTRY["birch_hard"]
            )
        grown = rates.wet_slope_hazard(d_season) * (end == "hard")
        flood_ok, beyond_f = self._wet_gate(jnp.full_like(wd, 99.0), fd, p, dtype)
        flood_h = rates.WET_HAZARD * beyond_f * self.cfg.wet_adults
        is_ = lambda k: jnp.asarray([n == k for n in names])  # noqa: E731
        other = jnp.asarray([n not in ("pine", "birch", "alder") for n in names]) & (end == "kind")
        slope = is_("pine") | is_("birch") | other
        g = jnp.where(is_("pine"), pine_g, jnp.where(is_("birch"), birch_g, fed_g))
        e = jnp.where(is_("birch"), birch_e, pine_e)
        return {"f_wet": jnp.where(slope, g, today.get("f_wet", drv["f_wet"])).astype(dtype),
                "est_ok": jnp.where(slope, drv["est_ok"] * flood_ok * e, today["est_ok"]).astype(dtype),
                "flood_hazard": jnp.where(slope, jnp.maximum(flood_h, grown), today["flood_hazard"]).astype(dtype)}

    def _wetness(self, f, cls):
        """Per cell and class if the ground supplies it, else the class value."""
        return (f["wetness"] if "wetness" in f else self._cw(self.wet, cls))[..., None]

    def _rates(self, state, f, p, cls=None, lay=None):
        cfg = self.cfg
        area = self.stand_area(state["frac"])
        h, n, pe, gather = self._elements(state, p)
        tau = self._tau(state, h, n, pe, area)
        light_mid, floor, caught = self._light(state, tau, lay)
        env = self._env(f, state, tau.sum(-1), p, cls)
        if cfg.drought_form in ("graded", "graded_growth", "graded_est"):
            env = env | {"drought_graded": True, "drought_est_gate": cfg.drought_form == "graded_growth",
                         "drought_growth_gate": cfg.drought_form == "graded_est"}
        elif cfg.drought_form == "line":
            env = env | {"drought_line": True, "drought_line_entry": cfg.drought_entry == "line"}
        elif cfg.drought_form != "gate":
            raise ValueError(f"unknown drought_form {cfg.drought_form!r}")
        drv = get("drivers", cfg.drivers).fn(env, p, cfg.off)
        full = state["frac"].shape + (self.T,)
        drv = {k: jnp.broadcast_to(v, full).astype(state["frac"].dtype) for k, v in drv.items()}
        if cfg.wet_rule == "limits":
            wet = self._wet(f, p, cls, full, state["frac"].dtype, drv, env.get("base_status"))
            if cfg.wet_years > 1:
                if "wet_streak" not in state:
                    raise ValueError("wet_years > 1: state lacks wet_streak")
                streak = jnp.where(wet["flood_hazard"] > 0, jnp.minimum(state["wet_streak"] + 1, cfg.wet_years), 0)
                if cls is None:
                    on = (state["frac"] > 0) * (1 - self.treeless)
                    streak = jnp.where(on[..., None], streak, 0)
                streak = streak.astype(state["wet_streak"].dtype)
                wet = wet | {"flood_hazard": jnp.where(streak >= cfg.wet_years, wet["flood_hazard"], 0.0).astype(state["frac"].dtype),
                             "_wet_streak": streak}
            drv = drv | wet
        elif cfg.wet_rule == "graded":
            wd = f.get("water_depth")
            wd = jnp.full(full[:-1] + (12,), 99.0) if wd is None else jnp.broadcast_to(wd, full[:-1] + (12,))
            f_wet = rates.wet_room(wd, p, cfg.wet_winter).astype(state["frac"].dtype)
            drv = drv | {"f_wet": f_wet, "f_flood": jnp.ones(full, state["frac"].dtype),
                         "flood_hazard": rates.WET_HAZARD * (1 - f_wet) * cfg.wet_death}
        if cfg.fertility == "forclim1994":
            n_av = jnp.broadcast_to(f.get("n_avail", cfg.n_avail), full[:-1])
            drv = drv | {"f_n": rates.f_nitrogen(n_av, p["ntol"]).astype(state["frac"].dtype)}
        if cfg.soil_food != "off":
            if "soil_food" not in f:
                raise ValueError("soil_food needs the ground's soil_food, per cell and class")
            drv = drv | {"f_food": jnp.broadcast_to(rates.f_soil_food(f["soil_food"], p), full).astype(state["frac"].dtype)}
        if cfg.exposure_height:
            if "gyc_share" not in f:
                raise ValueError("exposure_height needs the ground's gyc_share (Worrell's GYC over its zone's) per cell")
            cap = rates.stature_cap(p["h_max"], f["gyc_share"][..., None, None], p["yc_b"])
            drv = drv | {"h_cap": jnp.broadcast_to(cap, full).astype(state["frac"].dtype)}
        if cfg.esc_climate:
            if "dams" not in f:
                raise ValueError("esc_climate needs the ground's dams (DAMS windiness score) per cell")
            share = rates.esc_share(f["gdd5"][..., None, None], f["dams"][..., None, None], p, cfg.esc_floor)
            drv = drv | {"f_esc": jnp.broadcast_to(share, full).astype(state["frac"].dtype)}
        if cfg.very_poor != "off":
            vp = rates.very_poor(env["base_status"], p, cfg.very_poor_unsuitable, cfg.very_poor)
            dt = state["frac"].dtype
            if "f_poor" in vp:
                drv = drv | {"f_poor": jnp.broadcast_to(vp["f_poor"], full).astype(dt)}
            if "est_poor" in vp:
                drv = drv | {"est_ok": drv["est_ok"] * jnp.broadcast_to(vp["est_poor"], full).astype(dt)}
        for k in ("browsed", "browse_lost"):
            if k in f:
                drv = drv | {k: jnp.broadcast_to(f[k], full).astype(state["frac"].dtype)}
        if "browse_h" in f and ("browsed" in f or "browse_lost" in f):
            drv = drv | {"browse_h": jnp.broadcast_to(f["browse_h"][..., None], full).astype(state["frac"].dtype)}
        drv_e = {k: gather(v) for k, v in drv.items() if not k.startswith("_")}
        if cfg.establishment.startswith("huber2019"):
            drv = drv | rates.huber_flags(env, p, full, state["frac"].dtype)
        if cfg.stress_p is not None:
            hz = -float(np.log1p(-cfg.stress_p))
            if cfg.stress_p_sapling is not None:
                hz = jnp.where(rates.stem_dbh(h, pe) < rates.SAPLING_D, -float(np.log1p(-cfg.stress_p_sapling)), hz)
            drv_e = drv_e | {"stress_hazard": hz}
        elif cfg.stress_as == "hazard":
            drv_e = drv_e | {"stress_hazard": rates.STRESS_P}
        L = self._spot_light(state, self._light_at(light_mid, h))
        grow = get("growth", "optimum_times_reduction").fn
        g, R = grow(h, L, drv_e, pe, cfg.combine, cfg.light_curve, cfg.wet_combine)
        if cfg.young_light == "counted":  # the young grow by the saturating curve; light out: at its full-light value
            w = rates.young_weight(rates.stem_dbh(h, pe))
            g_y, R_y = grow(h, L, drv_e, pe, cfg.combine, "saturating", cfg.wet_combine)
            _, R_out = grow(h, jnp.ones_like(L), drv_e, pe, cfg.combine, cfg.light_curve, cfg.wet_combine)
            g, R = w * g_y + (1 - w) * g, w * R_y + (1 - w) * R
            pe = pe | {"_young_w": w, "_R_out": R_out}
        if cfg.growth_budget == "light" and cfg.growth_state != "diameter":
            s = self._budget(state, f, h, n, g, L, pe, floor if caught is None else 1 - caught, area)
            g, R = g * s, R * s
        if cfg.canopy == "forclim2009":  # Didion et al. 2009 eqs. 6-7
            ga1 = self._ga1(state, h, n, pe, area)
            clgf = jnp.minimum(rates.A_CLGF * ga1 / pe["fol_a1max"] * pe["lc"] / self.lc_mean, 1.0)
            g, R, pe = g * clgf, R * clgf, pe | {"clgf": clgf}
        if caught is not None:
            drv = drv | {"_caught": caught}
        return area, h, n, pe, floor, drv, drv_e, L, g, R

    def _budget(self, state, f, h, n, g, L, pe, floor, area, dd=None):
        """rates.light_budget's scale; rsds per cell, the same for every class of a cell. Share light
        by the leaf that shades in _tau, including shade or stand effects when selected."""
        rsds = rates.RSDS
        if "rsds" not in f and not self.cfg.light_even:
            raise ValueError("growth_budget light: the forcing gives no rsds; send it, or name light_even=True for rates.RSDS everywhere")
        if "rsds" in f:
            rsds = jnp.asarray(f["rsds"], state["frac"].dtype)
            rsds = rsds[(Ellipsis,) + (None,) * (state["frac"].ndim - rsds.ndim)]
        leaf = None
        if self.cfg.canopy == "forclim2009" or self.cfg.leaf_stem in ("forrester2017_stand", "forrester2017_density"):
            leaf = self._forclim_leaf(state, h, n, pe, area)
        s = rates.light_budget(h, n, g, L, pe, state["frac"].ndim, floor, area, rsds, dd, leaf)
        return s

    def stress_terms(self, state, f, p):
        """Per element: stems, height share of h_max, slow by the 0.03 cm floor, slow by R < 0.1."""
        p = self.live(p)
        _, h, n, pe, *_, g, R = self._rates(state, f, p)
        dd = rates.dbh(h + g, pe["h_max"]) - rates.dbh(h, pe["h_max"])
        x = (h - rates.H0) / (pe["h_max"] - rates.H0)
        return n, x, dd < rates.SLOW_DD, R < rates.STRESS_R

    def _need(self, f):
        """Settings that are on and read a ground field the forcing lacks raise, rather than run as if it were nought."""
        cfg, miss = self.cfg, []
        if cfg.wet_days in ("trial_entry", "direct_or_flood") and "water_depth" not in f:
            miss.append(f"{cfg.wet_days} reads the ground's water_depth")
        if cfg.wet_years > 1 and "flood_days" not in f and "water_depth" not in f:
            miss.append("wet_years > 1 reads the ground's flood_days or water_depth")
        if cfg.seedling_flood != "none" and "flood_days" not in f and "water_depth" not in f:
            miss.append("seedling_flood reads the ground's flood_days or water_depth")
        if (cfg.flood_entry or cfg.flood_limits != "library") and "flood_days" not in f:
            miss.append("flood_entry or flood_limits reads the ground's flood_days")
        if "storm" in cfg.disturbance and "gust" not in f:
            miss.append("disturbance with storm reads the ground's gust")
        if "fire" in cfg.disturbance and "burned" not in f:
            miss.append("disturbance with fire reads the ground's burned")
        if cfg.wet_slope is not None and "water_depth" not in f:
            miss.append("wet_slope reads the ground's water_depth")
        if cfg.seedling_wet is not None and "water_depth" not in f:
            miss.append("seedling_wet reads the ground's water_depth")
        if cfg.ground_layer != "off" and self.gl_warm and "gdd5" not in f:
            miss.append("ground kinds with warm_hi (bracken) read the ground's gdd5")
        if cfg.browse_shelter != "none" and "browse_lost" not in f:
            miss.append("browse_shelter turns away the ground's bites (browse_lost); weald's own deer are not sheltered")
        if cfg.seedling_stage and cfg.browse != "off" and "seedling_bitten" not in f:
            miss.append("seedling_stage under weald's own deer: the ground gives no seedling_bitten, and weald's deer do not bite seedlings")
        if miss:
            raise ValueError("; ".join(miss))

    def absent_diseases(self, lead):
        """Empty maps for a new or previously disease-free wood."""
        for y, x in self.cfg.disease_arrival[1]:
            if not (isinstance(y, int) and isinstance(x, int) and 0 <= y < lead[0] and 0 <= x < lead[1]):
                raise ValueError("disease_arrival cell outside grid")
        return {name: jnp.zeros(lead, bool) for name in rates.DISEASES if name in self.cfg.mortality}

    def infect(self, name, present, hosts, gcell, seed, year):
        """Last year's infected cells send pressure from trees still alive. New cells send next year."""
        start, cells, band = self.cfg.disease_arrival
        i = rates.DISEASES.index(name)
        radius = rates.DISEASE_REACH[band][i]
        k = spatial.infection_kernel(present.shape, self.cell_m, radius)
        source = hosts * present
        dose = jax.lax.conv_general_dilated(source[None, None], jnp.asarray(k, source.dtype)[None, None],
                                            (1, 1), "SAME")[0, 0]
        draw = rng.uniform(rng.cell_hash(gcell, seed, year, P_INFECTION[i]))
        origin = np.zeros(present.shape, bool)
        origin[tuple(np.asarray(cells).T)] = True
        return present | ((year == start) & origin) | (draw < -jnp.expm1(-dose))

    def _sprout_rate(self, state, d_now, pe):
        """Expected recruits per viable stump, using the diameter before the stem was lost."""
        cfg = self.cfg
        in_w = (d_now >= pe["sprout_d0"]) & (d_now <= pe["sprout_d1"])
        p_sp = jnp.broadcast_to(pe["sprout_p"], d_now.shape)
        for i, (xs, ys) in getattr(self, "_sprout_by_d", []):  # taxa whose share falls with stump size
            is_i = (jnp.arange(self.T) == i)[:, None] if cfg.representation == "bins" else state["tx"] == i
            p_sp = jnp.where(is_i, jnp.interp(d_now, jnp.asarray(xs), jnp.asarray(ys)) * pe["sprout_p"], p_sp)
        return in_w * p_sp

    def phase_a(self, state, f, p, year, seed, gcell, cls=None, *, lay=None, grid_cells=None):
        """Light, rates, seed production, mortality, growth. Returns state, seeds per stand
        (..., C, T), the stand floor light and drivers, and deaths per stand (..., C, T): all, and by cause."""
        cfg = self.cfg
        if cfg.dead_wood:
            state = self._age_wood(state)
        burnt, causes = 0.0, {}
        before = state
        losses = {}
        split = cfg.top_kill != "off"
        if "fire" in cfg.disturbance and "burned" in f:
            state, burnt = self._burn(state, f["burned"], f["fire_intensity"], p, gcell, seed, year, cls)
            causes["burnt"] = burnt
            if split:
                losses["burn"] = before["n"] - state["n"]
        if "storm" in cfg.disturbance and "gust" in f:
            standing = state["n"]
            state, blown = self._blow(state, f["gust"], f.get("gust_50"), p, gcell, seed, year, cls, f)
            burnt = burnt + blown
            causes["felled"] = blown
            if split:
                losses["blow"] = standing - state["n"]
        area, h, n, pe, floor, drv, drv_e, L, g, R = self._rates(state, f, p, cls, lay)
        missed = 1 - drv.pop("_caught") if "_caught" in drv else floor
        if cfg.wet_years > 1:
            state = state | {"wet_streak": drv.pop("_wet_streak")}
        seeds = get("seed", "per_crown_area").fn(h, drv_e, pe) * n
        could = get("seed", "per_crown_area").fn(h, drv_e | {"seed_ok": jnp.ones_like(drv_e["seed_ok"])}, pe) * n
        if cfg.ash_inherit is not None:
            state = state | {"_ash": self._ash_parents(state, seeds, could)}
        if cfg.mortality_size:
            a, k = rates.SIZE_MORT
            d_ref = pe["d_age"] if cfg.mortality_form == "size_at_age" else pe["d_max"]
            p_bg = jnp.minimum(a * (rates.stem_dbh(h, pe) / d_ref) ** k, 0.999)
            age = pe["mort_bg"] if cfg.mortality_form == "size_plus_age" else 0.0
            pe = pe | {"mort_bg": -jnp.log1p(-p_bg) + age}
        bush = None
        if cfg.stool_life is not None:  # death by size is a stem's: a bush sheds it, and dies of its own age
            bush_rule = rates.STOOL_LIFE[cfg.stool_life]
            bush = (pe["stool_life"] > 0) & (rates.stem_dbh(h, pe) >= rates.STOOL_LIFE_D - 1e-3)
            shed = jnp.where(bush, pe["mort_bg"], 0.0) if cfg.mortality_size else jnp.zeros_like(h)
            pe = pe | {"mort_bg": jnp.where(bush, np.log(100.0) / bush_rule["age"], pe["mort_bg"])}
        if cfg.growth_state == "diameter":
            d_now = rates.stem_dbh(h, pe)
            g_s, kg = self._slope(pe, L)
            fh = rates.f_h(h, pe["h_max"], g_s)
            if cfg.height_growth == "top_height":  # near h_max the height curve would carry D without bound
                cap = jnp.where(d_now < pe["d_cap"], rates.TOP_HEIGHT_CAP * R,
                                rates.dbh_increment(d_now, h, pe["h_max"], fh, pe["kg_cap"], R))
                dd_d = jnp.minimum(rates.top_height_dh(h, pe["h_max"], pe["th_b"], pe["th_c"]) * R / jnp.maximum(fh, 1e-6), cap)
            elif cfg.height_growth == "split":
                kg = pe["kg_split"]
                h_o = rates.h_open(d_now, pe["h_max"], g_s)
                dd_d = rates.dbh_increment(d_now, h_o, pe["h_max"], rates.f_h(h_o, pe["h_max"], g_s), kg, R)
            else:
                dd_d = rates.dbh_increment(d_now, h, pe["h_max"], fh, kg, R)
            if cfg.crowd_diameter:
                cover = (n * rates.crown_area(h, pe)).sum(-1) / jnp.maximum(area, 1e-9)
                dd_d = dd_d * jnp.minimum(1.0, jnp.maximum(cover, 1e-9) ** -rates.CROWD_K)[..., None]
            split = cfg.height_growth == "split"
            dh = rates.top_height_dh(h, pe["h_max"], pe["th_b"], pe["th_c"]) * R if split else None
            if split and cfg.split_room:  # the table's pace from ROOM_STEMS a ha up, the open-grown curve's for a lone tree
                cov = jnp.clip(n.sum(-1) * 1e4 / jnp.maximum(area, 1e-9) / rates.ROOM_STEMS, 0.0, 1.0)[..., None]
                dh = cov * dh + (1 - cov) * jnp.maximum(rates.h_open(d_now + dd_d, pe["h_max"], g_s) - h, 0.0)
            if split and cfg.split_follow:
                dd_d = jnp.minimum(dd_d, dh / jnp.maximum(fh, 1e-6))
            if "vig" in state:
                v_ = jnp.exp(cfg.vigour_sd * state["vig"] - cfg.vigour_sd ** 2 / 2)
                dd_d, dh = dd_d * v_, (dh * v_ if split else None)
            if "h_cap" in drv_e:  # the slowing toward h_max taken toward the cell's tallest height instead
                at_cap = jnp.clip(1 - h / jnp.maximum(drv_e["h_cap"], 1e-6), 0, 1) / jnp.maximum(1 - h / pe["h_max"], 1e-6)
                dd_d = dd_d * jnp.minimum(at_cap, 1.0)
                dh = dh * jnp.minimum(at_cap, 1.0) if split else None
            young = cfg.young_light == "counted"
            if young:  # slowness of the young by growth with the light part out
                dd_out = rates.dbh_increment(d_now, h, pe["h_max"], fh, kg, pe["_R_out"])
                if "h_cap" in drv_e:
                    dd_out = dd_out * jnp.minimum(at_cap, 1.0)
                if "vig" in state:
                    dd_out = dd_out * jnp.exp(cfg.vigour_sd * state["vig"] - cfg.vigour_sd ** 2 / 2)
                R_out = pe["_R_out"]
            if cfg.growth_budget == "light":  # price the wood the stem lays on: its own diameter gain, with the height that follows
                s = self._budget(state, f, h, n, dh if split else fh * dd_d, L, pe, missed, area, dd_d)
                if young:  # the young under taller crowns go nearly free, a thicket that is its own top pays (s**L)
                    s_l = s ** L
                    dd_out, R_out = dd_out * s_l, R_out * s_l
                    s = s ** (pe["_young_w"] * L + (1 - pe["_young_w"]))
                dd_d, g, R = dd_d * s, g * s, R * s
                dh = dh * s if split else None
            is_slow = (dd_d < rates.SLOW_DD) | (R < rates.STRESS_R)
            if young:
                is_slow = jnp.where(d_now < rates.YOUNG_SLOW_D, (dd_out < rates.SLOW_DD) | (R_out < rates.STRESS_R), is_slow)
                l0 = rates.young_l0_at(h, pe["yl0"], pe["yl1"], pe["yl2"])
                p0, mm = cfg.young_p0, cfg.young_m
                if cfg.young_shade_light is not None:  # LPJ-GUESS's shade-intolerant class (est_max 0.2) by its own pair
                    light = pe["est_max"] >= rates.EST_MAX_INTOLERANT
                    p0, mm = jnp.where(light, cfg.young_shade_light[0], p0), jnp.where(light, cfg.young_shade_light[1], mm)
                if cfg.young_shade == "petritan":
                    hz_sh = pe["_young_w"] * pe["shade_h5"] * jnp.exp(-(L - rates.SHADE_L5) / pe["shade_s"])
                elif cfg.young_shade == "measured":  # the counted rule where no count stands (yd_on 0)
                    meas = pe["yd_c"] + pe["yd_a"] * jnp.exp(-(L - rates.SHADE_L5) / pe["yd_s"])
                    told = -jnp.log1p(-rates.young_shade_p(L, l0, p0, mm))
                    hz_sh = pe["_young_w"] * jnp.where(pe["yd_on"] > 0, meas, told)
                else:
                    hz_sh = -pe["_young_w"] * jnp.log1p(-rates.young_shade_p(L, l0, p0, mm))
                if bush is not None:
                    hz_sh = jnp.where(bush, rates.stool_dark_hz(L, bush_rule, p0, mm), hz_sh)
                drv_e = drv_e | {"shade_young_hz": hz_sh}
            if cfg.stool_size:  # a stool at full size is not a slow tree
                dd_d = jnp.clip(jnp.minimum(dd_d, pe["d_stool"] - d_now), 0.0)
        else:
            is_slow = rates.slow_growth(h, g, R, pe, cfg.stress_capped)
        reach = h < drv_e.get("browse_h", cfg.browse_h)
        if "browse_lost" in drv_e:  # held down: growth browsed off after slowness is judged, so it is not starvation
            keep = 1 - jnp.clip(drv_e["browse_lost"], 0, 1) * reach
            g = g * keep
            if cfg.growth_state == "diameter":
                dd_d = dd_d * keep
                dh = dh * keep if cfg.height_growth == "split" else dh
        bins = cfg.representation == "bins"
        if bins:
            s = state["slow"]
            s = jnp.where(((s.sum(-1) > 0) | (n <= 0))[..., None], s, fresh(n))  # stems with no history recorded are fresh
            up = jnp.concatenate([jnp.zeros_like(s[..., :1]), s[..., :-2], s[..., -2:-1] + s[..., -1:]], -1)
            slow = jnp.where(is_slow[..., None], up, s.sum(-1, keepdims=True) * fresh(n))
        else:
            slow = jnp.where(is_slow, state["slow"] + 1, 0.0)
        if cls is None:  # no count on stands that cannot hold trees
            on = (state["frac"] > 0) * (1 - self.treeless)
            slow = slow * on[(Ellipsis,) + (None,) * (slow.ndim - on.ndim)]
        drv_e = drv_e | {"light": jnp.where(rates.stem_dbh(h, pe) < rates.SAPLING_D, L, 1.0)}  # shade_light: saplings, as measured
        d_e = rates.stem_dbh(h, pe)
        drv_e = drv_e | {"dd": dd_d if cfg.growth_state == "diameter" else rates.stem_dbh(h + g, pe) - d_e, "dbh": d_e}
        if "ash_dieback" in cfg.mortality:
            if "tol" not in state:
                raise ValueError("ash_dieback: these trees grew without the disease; give them draw_tolerance first")
            drv_e = drv_e | {"tol": state["tol"]}
            if cfg.ash_inherit is not None:
                if "ash_a" not in state:
                    raise ValueError("ash_inherit: these trees grew without it; give them draw_tolerance first")
                drv_e = drv_e | {"spared_line": rates.spared_line(state["ash_a"], cfg.ash_inherit[0], pe["dis_spared"])}
        counted_from = rates.GROWTH_DEATH_SIZES[0] if "growth_size" in cfg.mortality else rates.GROWTH_DEATH_D if "growth_table" in cfg.mortality else None
        slow_on = jnp.ones_like(d_e, bool) if counted_from is None else d_e < counted_from  # the counts hold every cause: no slow death on top (shade_young ends at YOUNG_D)
        if cfg.young_slow:
            slow_on = slow_on & (d_e >= rates.SAPLING_D)
        if counted_from is not None or cfg.young_slow:
            drv_e = drv_e | {"slow_on": slow_on.astype(d_e.dtype)}
        if bush is not None:  # stopped by shade alone: stems go and the bush stays; stopped with light given back, it dies as any tree
            shaded = bush & (dd_out >= rates.SLOW_DD) & (R_out >= rates.STRESS_R)
            drv_e = drv_e | {"slow_on": drv_e.get("slow_on", jnp.ones_like(d_e)) * ~shaded}
            shed = shed - jnp.log1p(-bush_rule["shed"]) * (shaded & (slow >= rates.SLOW_YEARS))
        slow_read = slow
        spans = {k: v for k, v in (("dd_bar", cfg.growth_mean), ("dd_bar5", rates.YOUNG_SLOW_YEARS if cfg.young_slow or cfg.slow_mean else 0)) if v}
        if spans:  # one count of years held serves every mean, each over min(count, its span)
            k_all = jnp.minimum(state["dd_n"].astype(d_e.dtype) + 1.0, max(spans.values()))
            bars = {k: state[k] + (drv_e["dd"] - state[k]) / jnp.minimum(k_all, v) for k, v in spans.items()}
            state = state | {k: jnp.where(n > 0, b, 0).astype(state[k].dtype) for k, b in bars.items()}
            state = state | {"dd_n": jnp.where(n > 0, k_all, 0).astype(state["dd_n"].dtype)}
            if "dd_bar" in bars:
                drv_e = drv_e | {"dd_table": bars["dd_bar"]}
            if cfg.slow_mean:  # three slow years running stands for a mean under SLOW_DD over five, once a tree has five
                slow_read = jnp.where(d_e >= rates.SAPLING_D, rates.SLOW_YEARS * ((bars["dd_bar5"] < rates.SLOW_DD) & (k_all >= rates.YOUNG_SLOW_YEARS)), slow)
            if cfg.young_slow:
                drv_e = drv_e | {"young_slow_hz": jnp.where(n > 0, -jnp.log1p(-rates.young_slow_p(jnp.where(n > 0, bars["dd_bar5"], 0.0), pe["ys_who"], cfg.young_slow)), 0.0),  # empty slots hold no mean
                                 "young_slow_on": (k_all >= rates.YOUNG_SLOW_YEARS).astype(d_e.dtype)}  # none before five years to its mean
        if bins:  # hazard of the stressed share mixed with that of the rest
            f_st = slow[..., -1]
            z = jnp.zeros_like(n)
            h0 = [m(R, drv_e | {"slow_years": z}, pe) for m in self.mort]
            h1 = [m(R, drv_e | {"slow_years": z + rates.SLOW_YEARS}, pe) for m in self.mort]
            p0, p1 = 1 - jnp.exp(-sum(h0)), 1 - jnp.exp(-sum(h1))
            p_die = (1 - f_st) * p0 + f_st * p1
            hz_i = [(1 - f_st) * a + f_st * b for a, b in zip(h0, h1)]
            s0, s1 = sum(h0), sum(h1)  # each group's own deaths shared by its own hazards
            share_i = [(1 - f_st) * p0 * a / jnp.where(s0 > 0, s0, 1.0) + f_st * p1 * b / jnp.where(s1 > 0, s1, 1.0)
                       for a, b in zip(h0, h1)]
        else:
            hz_i = [m(R, drv_e | {"slow_years": slow_read}, pe) for m in self.mort]
            if cfg.disease_arrival is not None:
                ba = n * rates.basal_area(h, pe) * self.speaks(state["frac"])[..., None]
                for i, name in enumerate(cfg.mortality):
                    if name in rates.DISEASES:
                        # Positive ungated hazard selects exactly the susceptible sizes and tolerance draws.
                        by_class = (ba * (hz_i[i] > 0)).sum(-1)
                        if lay is not None:
                            by_class = lay(by_class)
                        hosts = by_class.sum(-1) * (10000 / self.cell_area)
                        cells = gcell if lay is None else grid_cells
                        present = self.infect(name, state[name], hosts, cells, seed, year)
                        state = state | {name: present}
                        gate = present if lay is None else lay.gather_cell(present)
                        hz_i[i] = hz_i[i] * gate[..., None, None]
            hz = sum(hz_i)
            p_die = 1 - jnp.exp(-hz)
            share_i = [p_die * h_ / jnp.where(hz > 0, hz, 1.0) for h_ in hz_i]
        if cfg.resprout == "stump":  # share of these deaths that leave a live stump, by cause
            w = [rates.STUMP_LEFT[name] for name in cfg.mortality]
            if cfg.stool_keep:  # a stool lets a shaded stem go and keeps its base
                w = [jnp.where(pe["stool_keep"] > 0, 1.0, w_) if CAUSE_OF[name] == "slow" else w_ for w_, name in zip(w, cfg.mortality)]
            tot = sum(jnp.broadcast_to(h_, p_die.shape) for h_ in hz_i)
            stump = sum(w_ * jnp.broadcast_to(h_, p_die.shape) for w_, h_ in zip(w, hz_i)) / jnp.where(tot > 0, tot, 1.0)
        p_mort = p_die
        if "browsed" in drv_e:  # killed by browsing: a share of the stems within reach, set by the ground
            p_die = 1 - (1 - p_die) * (1 - jnp.clip(drv_e["browsed"], 0, 1) * reach)
            if cfg.resprout == "stump":
                stump = (p_mort * stump + (p_die - p_mort) * rates.STUMP_LEFT["browsed"]) / jnp.where(p_die > 0, p_die, 1.0)

        ch = rng.cell_hash(gcell, seed, year, P_MORT)
        hm = self._eh(ch, self._eshape(n)[1:], cls, slots=True)
        whole = cfg.number == "whole"
        if cfg.representation == "bins":
            deaths = self._take(n, p_die, hm) if whole else n * p_die
        else:
            deaths = self._take(n, p_die, hm) if cfg.cohort_sizes else n * (rng.uniform(hm) < p_die)
        deaths = jnp.minimum(deaths, n)
        stumps = deaths * stump if cfg.resprout == "stump" else None
        # browsed: stems that would have lived the year but for the deer; one that slowness and deer would both have
        # killed goes to slowness, so it is a lower bound on the deer's part
        per_p = deaths / jnp.where(p_die > 0, p_die, 1.0)
        by_cause = {"browsed": per_p * (p_die - p_mort)}
        for name, sh in zip(cfg.mortality, share_i):
            c = CAUSE_OF[name]
            by_cause[c] = by_cause.get(c, 0.0) + per_p * jnp.broadcast_to(sh, p_die.shape)
        if bins:  # survivors, however many, keep the classes' expected surviving proportions
            keep = jnp.concatenate([slow[..., :-1] * (1 - p0)[..., None], slow[..., -1:] * (1 - p1)[..., None]], -1)
            ct = keep.sum(-1, keepdims=True)
            slow = jax.lax.optimization_barrier(jnp.where(ct > 0, keep / jnp.where(ct > 0, ct, 1.0), 0.0))
        n = n - deaths
        interval = cfg.reset_besides_wind if cfg.disturbance == "storm+reset" else cfg.disturbance_interval if cfg.disturbance == "reset" else None
        pd = get("disturbance", "patch_reset").fn(interval) if interval else 0.0
        if "scour" in f:  # independent events
            pd = 1 - (1 - pd) * (1 - f["scour"])
        if interval or "scour" in f:
            pd = jnp.broadcast_to(pd, state["frac"].shape)
            hd = self._eh(rng.cell_hash(gcell, seed, year, P_DIST), (), cls)
            tail = (None, None) if cfg.representation == "bins" else (None,)
            ix = (Ellipsis,) + tail
            if whole:
                killed = n * (rng.uniform(hd) < pd)[ix]
            else:
                killed = n * pd[ix]
            if cfg.reset_spares_below > 0:
                killed = killed * (h >= cfg.reset_spares_below)
            deaths = deaths + killed
            by_cause["reset"] = killed
            if stumps is not None:
                stumps = stumps + killed * rates.STUMP_LEFT["reset"]
            n = n - killed

        if cfg.dead_wood:
            state = state | {"standing": state["standing"] + self._wood_volume(state, deaths, h, pe)}
        ks = ()
        if cfg.representation == "bins":
            slow, ks = _ride(state, slow)
        if self.mean_bins:  # each class grows at its own mean and moves whole to the class holding the new mean
            hg = jnp.minimum(h + fh * dd_d, pe["h_max"])
            dg = d_now + dd_d
            ratio = jnp.asarray(self._ratio)[:, None]
            dest = jnp.clip(jnp.floor(jnp.log(jnp.maximum(dg, 1e-9) / self._lo) / ratio).astype(jnp.int32), 0, cfg.n_bins - 1)
            oh = jax.nn.one_hot(dest, cfg.n_bins, dtype=n.dtype)  # (..., K, K')
            mv = lambda x: jnp.einsum("...k,...kj->...j", x, oh)  # noqa: E731
            n_new = mv(n)
            div = jnp.where(n_new > 0, n_new, 1.0)
            s_new = jnp.einsum("...ka,...kj->...ja", n[..., None] * jnp.where((n > 0)[..., None], slow, 0.0), oh)
            state = state | {"n": n_new, "slow": jnp.where((n_new > 0)[..., None], s_new / div[..., None], 0.0),
                             "h": jnp.where(n_new > 0, mv(n * hg) / div, 0.0),
                             "d": jnp.where(n_new > 0, jnp.sqrt(mv(n * dg ** 2) / div), 0.0)}
        elif self.dbh_bins:  # every stem gains f_h dD at the rate it crosses classes; crossers take their height along
            v = dd_d
            if cfg.bin_flux == "face":
                ns = self.bin_substeps
                v = jnp.where(jnp.arange(cfg.n_bins) < cfg.n_bins - 1, ns * self._outflow(dd_d, self.dx, 1.0 / ns) * self.dx, dd_d)
            hg = jnp.minimum(h + fh * v, pe["h_max"])
            n, slow, hg = self._advect(n, dd_d, gcell, seed, year, cls, slow=jnp.where((n > 0)[..., None], slow, 0.0),
                                       q=hg)
            state = state | {"n": n, "slow": slow, "h": jnp.where(n > 0, hg, 0.0)}
        elif cfg.representation == "bins":
            n, slow = self._advect(n, g, gcell, seed, year, cls, slow=jnp.where((n > 0)[..., None], slow, 0.0))
            state = state | {"n": n, "slow": slow}
        else:
            hh = h
            if cfg.growth_state == "diameter":
                hh = jnp.minimum(h + (dh if cfg.height_growth == "split" else fh * dd_d), pe["h_max"])
                dg = d_now + dd_d
                if bush is not None:
                    dg, hh = rates.stool_shed(dg, hh, jnp.where(bush, shed, 0.0))
                state = state | {"d0": dg - rates.dbh(hh, pe["h_max"])}
            for _ in range(cfg.substeps if cfg.growth_state == "height" else 0):
                gi, _ = get("growth", "optimum_times_reduction").fn(hh, L, drv_e, pe, cfg.combine, cfg.light_curve, cfg.wet_combine)
                hh = hh + gi * pe.get("clgf", 1.0) / cfg.substeps
            if cfg.dbh_growth != "allometric":
                dd = rates.dbh(hh, pe["h_max"]) - rates.dbh(h, pe["h_max"])
                if cfg.dbh_growth == "past_cap":
                    past = (hh - rates.H0) / (pe["h_max"] - rates.H0) >= rates.X_MAX
                    want = jnp.where(past, jnp.maximum(dd, rates.dd_at_cap(R, pe)), dd)
                else:
                    d = rates.stem_dbh(h, pe)
                    want = jnp.where(state["tx"] == self.pine, rates.dd_published(d, cfg.dbh_growth), dd)
                state = state | {"d0": state["d0"] + want - dd}
            state = state | {"n": n, "h": jnp.where(n > 0, hh, 0.0), "slow": jnp.where(n > 0, slow, 0.0)}
            if "d0" in state:
                state = state | {"d0": jnp.where(n > 0, state["d0"], 0.0)}
        state = state | _land(state, state["slow"], ks)
        named = [c for c, v in by_cause.items() if not isinstance(v, float)]
        seeds_t, could_t, deaths_t, *by = self._per_taxon_many(state, [seeds, could, deaths] + [by_cause[c] for c in named])
        seeds_t = seeds_t * (1 - self._cw(self.treeless, cls))[..., None]
        could_t = could_t * (1 - self._cw(self.treeless, cls))[..., None]
        deaths_t = deaths_t + burnt
        causes = causes | dict(zip(named, by))
        if cfg.resprout == "stump":  # handed to phase_b within the step, never carried between steps
            sprouts = self._per_taxon(state, stumps * self._sprout_rate(state, d_now, pe))
            if losses:
                h0, _, pe0, _ = self._elements(before, p)
                rate = self._sprout_rate(before, rates.stem_dbh(h0, pe0), pe0)
                for cause, lost in losses.items():
                    _, _, shoots = rates.disturbance_fates(lost, cause, cfg.top_kill, rate)
                    sprouts = sprouts + self._per_taxon(before, shoots)
            state = state | {"sprouts": sprouts}
        return state, seeds_t, floor, drv, {"deaths": deaths_t, "could": could_t} | causes, area

    @staticmethod
    def _outflow(g, dx, dt):
        """Share of each class that crosses its upper face in dt, for stems spread evenly over the class: trace the
        face back through the growth rate interpolated linearly between class centres (two-stage Runge-Kutta).
        Growth that speeds up across a class then carries its stems out at the face's rate, not the centre's."""
        nxt = jnp.concatenate([g[..., 1:], g[..., -1:]], -1)
        prv = jnp.concatenate([g[..., :1], g[..., :-1]], -1)

        def rate(x):  # x: offset from the class centre, in (-dx/2, dx/2]
            hi = g + (nxt - g) * jnp.clip(x / dx, 0, 1)
            lo = g + (g - prv) * jnp.clip(x / dx, -1, 0)
            return jnp.where(x >= 0, hi, lo)

        face = 0.5 * dx
        v0 = rate(face)
        v1 = rate(face - dt * v0)
        return jnp.clip(dt * 0.5 * (v0 + v1) / dx, 0, 1)

    def _advect(self, n, g, gcell, seed, year, cls=None, slow=None, q=None):
        """Upwind transfer of stems between fixed classes; substeps keep Courant <= 1. The slow-year
        distribution (..., K, A) and a per-stem quantity q (..., K) move with the stems: each class mixes what
        stays with what arrives. Returns (n, slow), or (n, slow, q) when q is given."""
        ns = self.bin_substeps
        dx = self.dx if self.dbh_bins else self.dh
        phi = self._outflow(g, dx, 1.0 / ns) if self.cfg.bin_flux == "face" else jnp.clip(g / ns / dx, 0, 1)
        phi = phi.at[..., -1].set(0.0)
        whole = self.cfg.number == "whole"
        slow = jnp.zeros(n.shape + (SLOW_CLASSES,)) if slow is None else slow
        shift = lambda x: jnp.pad(x[..., :-1], [(0, 0)] * (x.ndim - 1) + [(1, 0)])  # noqa: E731
        shift_k = lambda x: jnp.pad(x[..., :-1, :], [(0, 0)] * (x.ndim - 2) + [(1, 0), (0, 0)])  # noqa: E731
        for s in range(ns):
            share = jnp.broadcast_to(phi, n.shape)
            if self.cfg.bin_order != "first":
                ahead = jnp.pad(n[..., 1:], [(0, 0)] * (n.ndim - 1) + [(0, 1)]) - n
                behind = n - shift(n)
                lim = _limiter(self.cfg.bin_order, ahead, behind)
                up_x = jnp.clip(share * n + 0.5 * share * (1 - share) * lim, 0.0, n)
                share = jnp.where(n > 0, up_x / jnp.where(n > 0, n, 1.0), 0.0) * (phi > 0)
            if whole:
                hg = self._eh(rng.cell_hash(gcell, seed, year, P_GROW + 10 * s), n.shape[-2:], cls)
                up = self._take(n, share, hg)
            else:
                up = n * share
            stay = n - up
            arrive = shift(up)
            slow = mix(stay, slow, arrive, jnp.where(arrive[..., None] > 0, shift_k(up[..., None] * slow)
                                                     / jnp.where(arrive > 0, arrive, 1.0)[..., None], 0.0))
            if q is not None:
                tot = stay + arrive
                q = jnp.where(tot > 0, (stay * q + shift(up * q)) / jnp.where(tot > 0, tot, 1.0), q)
            n = stay + arrive
        return (n, slow) if q is None else (n, slow, q)

    def seed_density(self, seeds_t, area, tiled=None, K=None):
        """Seeds per m2 arriving at each stand, (..., C, T). K: kernels in place of the kinds' own."""
        cfg = self.cfg
        if cfg.dispersal == "none":  # seed stays in its cell, shared by the cell's stands
            cell = seeds_t.sum(-2, keepdims=True) / jnp.maximum(area.sum(-1), 1e-9)[..., None, None]
            dens = jnp.broadcast_to(cell, seeds_t.shape)
        else:
            P = seeds_t.sum(-2)  # (..., ny, nx, T) seeds leaving each cell
            K = self.K if K is None else K
            if tiled is None:
                landed = disperse(P, K, cfg.edges, cfg.disperse_method)
            else:
                landed = disperse_tiled(P, K, cfg.edges, *tiled)
            dens = jnp.broadcast_to((landed / self.cell_area)[..., None, :], seeds_t.shape)
        return dens

    def rook_density(self, seeds_t):
        """Seeds per m2 that rooks bury at each stand, (..., C, T), before the landing stand's openness."""
        landed = disperse(seeds_t.sum(-2) * self.rook_share, self.K_rook, self.cfg.edges, self.cfg.disperse_method)
        return jnp.broadcast_to((landed / self.cell_area)[..., None, :], seeds_t.shape)

    def directed_bird_density(self, seeds_t, share, K_ring, floor, area):
        """Seeds per m2 carried by birds (share, K_ring) and directed to reachable land stands in proportion to
        floor light (bird_target 'light') or floor light squared ('open'). Preserves boundary and treeless losses
        while conserving carried seed where reachable land receives light. With no lit destination, the carried share is lost."""
        land = 1 - self.treeless
        w = jnp.clip(floor, 0.0, 1.0) * land
        if self.cfg.bird_target == "open":
            w = w * w
        w_cell = (w * area).sum(-1, keepdims=True) / self.cell_area
        land_cell = (land * area).sum(-1, keepdims=True) / self.cell_area
        k1 = K_ring[:1]
        reach_w = disperse(w_cell, k1, self.cfg.edges, self.cfg.disperse_method)
        reach_m = disperse(land_cell, k1, self.cfg.edges, self.cfg.disperse_method)
        mean_w = reach_w / jnp.maximum(reach_m, 1e-12)
        src = seeds_t.sum(-2) * share
        scaled = jnp.where(mean_w > 0, src / jnp.where(mean_w > 0, mean_w, 1.0), 0.0)
        landed = disperse(scaled, K_ring, self.cfg.edges, self.cfg.disperse_method)
        return (landed / self.cell_area)[..., None, :] * w[..., None]

    def phase_b(self, state, dens, floor, drv, f, p, year, seed, gcell, area, cls=None, est=None):
        """Establishment and soil. Returns state and recruits per (..., C, T)."""
        cfg = self.cfg
        if cfg.soil == "tracked":
            soil = state["soil"]
        else:
            soil = jnp.broadcast_to(f["soil_maturity"][..., None], state["soil"].shape)
        if cfg.establishment.startswith("huber2019"):
            ev = rng.uniform(self._eh(rng.cell_hash(gcell, seed, year, P_EST_EVENT), (2,), cls))
            standing = state["n"].sum(-1) if cfg.representation != "bins" else state["n"].sum((-1, -2))
            sd = -jnp.expm1(-dens / rates.SEED_HALF)
            n_new = rates.huber_recruits(floor, drv, p, area, standing, sd, ev[..., 0], ev[..., 1],
                                         cfg.number == "whole", weighted=cfg.establishment == "huber2019_seeded")
            rate = n_new / jnp.maximum(area, 1e-9)[..., None] * (cfg.est_cap > 0)
        elif cfg.establishment in ("counted_seed", "counted_young"):
            if cfg.establishment == "counted_seed":
                spt = p["seeds_per"] if "seeds_per" in p else rates.seeds_per_tree(list(self.taxa), cfg.seeds_per_tree, cfg.seeds_end, cfg.est_light == "score")
            else:  # seeds for one young tree: the kind's crop over its young a m2 of crown, so the crop cancels where seed is thin
                spt = p["seed_m2"] / p["young_m2"]
            half = p["est_max"] * jnp.asarray(spt, p["est_max"].dtype)
            door = self._door(floor, p)
            lit = door * drv["est_ok"] * (cfg.est_cap > 0)
            land = area * (1 - self._cw(self.treeless, cls))  # ground where seed is past the cap, whether or not anything can enter there
            if cfg.entry_cap == "none":
                if cfg.entry_room is not None:
                    raise ValueError("entry_cap none has no shared room: leave entry_room None")
                rate = dens / jnp.asarray(spt, dens.dtype) * lit
                state = state | {"_capped": land[..., None] * jnp.zeros_like(dens)}
                if cfg.observe_entry:
                    pre = dens / jnp.asarray(spt, dens.dtype)
                    state = state | {"_entry": jnp.stack([dens, pre, pre, pre * door, rate], -1) * land[..., None, None]}
            elif cfg.entry_room is None:
                rate = p["est_max"] * -jnp.expm1(-dens / half) * lit
                state = state | {"_capped": land[..., None] * (dens >= CAPPED * half)}
                if cfg.observe_entry:
                    room = p["est_max"] * -jnp.expm1(-dens / half)
                    state = state | {"_entry": jnp.stack([dens, dens / jnp.asarray(spt, dens.dtype), room, room * door, rate], -1) * land[..., None, None]}
            else:  # one room: each kind meets the others' offers only so far as they have its light (and, outside, its fit)
                light = rates.light_response(floor[..., None], rates.est_threshold(p))
                offer = dens / jnp.asarray(spt, p["est_max"].dtype) * (cfg.est_cap > 0)
                rate, E, offer = rates.shared_room(offer, light, drv["est_ok"], cfg.entry_room, cfg.entry_fit)
                state = state | {"_capped": land[..., None] * (E >= CAPPED * cfg.entry_room) * (offer > 0)}
                if cfg.observe_entry:
                    room = offer * jnp.where(E > 0, cfg.entry_room * -jnp.expm1(-E / cfg.entry_room) / jnp.where(E > 0, E, 1.0), 1.0)
                    pre = offer / jnp.where(drv["est_ok"] > 0, drv["est_ok"], 1.0) if cfg.entry_fit != "outside" else offer
                    state = state | {"_entry": jnp.stack([dens, pre, room, room * light, rate], -1) * land[..., None, None]}
        elif cfg.establishment.startswith("forclim1994"):
            rate = rates.forclim94_recruits(floor[..., None], drv["est_ok"], p) * (cfg.est_cap > 0)
            if cfg.establishment == "forclim1994_seeded":
                rate = rate * -jnp.expm1(-dens / rates.SEED_HALF)
        else:
            rate = get("establishment", "shared_cap_then_filters").fn(
                dens, floor[..., None], drv, soil[..., None], p, cfg.est_cap, cfg.off
            )
        if "est_scale" in f:
            rate = rate * f["est_scale"]
        if est is not None:  # ground plants hold seedlings back
            if cfg.count_once and cfg.entry_ground_ref is None:
                raise ValueError("count_once with ground plants: name entry_ground_ref, the est of the grassland the counts came from")
            ref = jnp.asarray(rates.entry_ground_ref(list(self.taxa)), rate.dtype) if cfg.entry_ground_ref == "counted" else cfg.entry_ground_ref
            rate = rate * (est[..., None] / ref if cfg.count_once else est[..., None])
        exp_n = rate * area[..., None] * (1 - self._cw(self.treeless, cls))[..., None]
        if cfg.seedling_stage:
            exp_n, state = self._seedlings(state, exp_n, floor, drv, f, p)
        ash_new = state.get("_ash")
        state = {k: v for k, v in state.items() if k != "_ash"}
        if cfg.observe_due:  # young expected before the draw, beside the recruits placed
            state = state | {"_due": exp_n}
        hr = self._eh(rng.cell_hash(gcell, seed, year, P_RECRUIT), exp_n.shape[-1:], cls)
        if cfg.number != "whole":
            rec = exp_n
        elif cfg.draws == "binomial":
            rec = rng.poisson(exp_n, hr)
        else:
            rec = rng.sround(exp_n, hr)
        sp = None
        if "sprouts" in state:  # past the seed and establishment gates, not the light they grow in
            sp = state["sprouts"]
            state = {k: v for k, v in state.items() if k != "sprouts"}
            if cfg.number == "whole":
                sp = rng.sround(sp, self._eh(rng.cell_hash(gcell, seed, year, P_SPROUT), sp.shape[-1:], cls))
        lump = None
        if cfg.young_lump is not None:  # small only while the kind has under one tree's worth here and no sprout this year
            spk = self.speaks(state["frac"])
            pl = jnp.broadcast_to(jnp.maximum(cfg.young_lump, 1.0 / jnp.where(spk > 0, spk, 1.0))[..., None], exp_n.shape)
            have = (state["n"][..., None, :] * (state["tx"][..., None, :] == jnp.arange(self.T)[:, None])).sum(-1)
            lump = (exp_n > 0) & (exp_n < pl) & (have < 1.0) & ((sp <= 0) if sp is not None else True)
            ul = rng.uniform(self._eh(rng.cell_hash(gcell, seed, year, P_LUMP), exp_n.shape[-1:], cls))
            rec = jnp.where(lump, (ul < exp_n / pl).astype(rec.dtype), rec)
        if sp is not None:
            rec = rec + sp
        if cfg.representation == "bins":
            n_was = state["n"]
            n0 = state["n"][..., 0]
            s_keep = state["slow"][..., 0, :]
            s0 = mix(n0, state["slow"][..., 0, :], rec, fresh(rec))
            state = state | {"n": state["n"].at[..., 0].set(n0 + rec), "slow": state["slow"].at[..., 0, :].set(s0)}
            if self.mean_bins:  # undo the class-0 add, then enter ENTRY_SIZES sizes at sapling_dbh_sd
                state = state | {"n": state["n"].at[..., 0].set(n0), "slow": state["slow"].at[..., 0, :].set(s_keep)}
                state = self._enter_sizes(state, rec, gcell, seed, year, cls)
            elif self.dbh_bins:
                tot = n0 + rec
                h0 = (n0 * state["h"][..., 0] + rec * rates.H0) / jnp.where(tot > 0, tot, 1.0)
                state = state | {"h": state["h"].at[..., 0].set(jnp.where(tot > 0, h0, 0.0))}
            state = state | _joined(state, n_was)
        else:
            hp = self._eh(rng.cell_hash(gcell, seed, year, P_PLACE), (self.T + 1,), cls)
            uu = rng.uniform(hp)
            if cfg.cohort_sizes:
                state, rec = self._place_cohorts(state, rec, floor, p, uu, gcell, seed, year, cls)
            was_free = state["n"] <= 0
            if not cfg.cohort_sizes:
                state, rec = self._place(state, rec, uu[..., 0], uu[..., 1:])
            if lump is not None:
                lumped = was_free & (state["n"] > 0) & jnp.take_along_axis(lump, state["tx"], -1)
                state = state | {"n": jnp.where(lumped, jnp.take_along_axis(pl, state["tx"], -1), state["n"])}
                rec = jnp.where(lump, rec * pl, rec)
            if "dd_n" in state:  # a new tree has no growth to its name
                fresh_t = was_free & (state["n"] > 0)
                state = state | {k: jnp.where(fresh_t, 0, state[k]).astype(state[k].dtype) for k in ("dd_bar", "dd_bar5", "dd_n") if k in state}
            if "vig" in state:  # a new tree draws its vigour; the living carry theirs a year on; an empty slot holds none
                z = _normal(rng.uniform(self._eh(rng.cell_hash(gcell, seed, year, P_VIGOUR), state["n"].shape[-1:], cls, slots=True)))
                k = cfg.vigour_keep
                carried = jnp.where(was_free, z, k * state["vig"] + (1 - k * k) ** 0.5 * z)
                state = state | {"vig": jnp.where(state["n"] > 0, carried, 0.0).astype(state["vig"].dtype)}
            if "spot" in state:  # a new tree stands where its kind got in; the living stay, as the canopy over them slowly changes
                u, v = (rng.uniform(self._eh(rng.cell_hash(gcell, seed, year, k), state["n"].shape[-1:], cls, slots=True)) for k in (P_SPOT_IN, P_SPOT))
                k = cfg.light_spots_keep
                spot = jnp.where(was_free, self._enter_spots(state["tx"], floor, p, u), k * state["spot"] + (1 - k * k) ** 0.5 * _normal(v))
                state = state | {"spot": jnp.where(state["n"] > 0, spot, 0.0).astype(state["spot"].dtype)}
            if "tol" in state:  # a new tree draws once whether ash dieback spares it, and keeps the draw for life
                u = rng.uniform(self._eh(rng.cell_hash(gcell, seed, year, P_TOLERANT), state["n"].shape[-1:], cls, slots=True))
                state = state | {"tol": jnp.where(was_free, u, state["tol"]).astype(state["tol"].dtype)}
            if ash_new is not None:
                u, v = (rng.uniform(self._eh(rng.cell_hash(gcell, seed, year, k), state["n"].shape[-1:], cls, slots=True)) for k in (P_ASH_POOL, P_ASH_PASSED))
                a = rates.ash_from_pools(ash_new, u, _normal(v)) * (state["tx"] == list(self.taxa).index("ash"))
                state = state | {"ash_a": jnp.where(was_free, a, state["ash_a"]).astype(state["ash_a"].dtype)}
            if cfg.sapling_dbh_sd > 0 and "d0" in state and not cfg.cohort_sizes:
                u = rng.uniform(self._eh(rng.cell_hash(gcell, seed, year, P_SAPLING_DBH), state["n"].shape[-1:], cls, slots=True))
                z = _normal(u)
                new = was_free & (state["n"] > 0)
                state = state | {"d0": state["d0"] + jnp.where(new, cfg.sapling_dbh_sd * z, 0.0)}
        if cfg.soil == "tracked":
            cover = 1 - floor
            state = state | {"soil": state["soil"] + 0.3 + 0.7 * cover}
        else:
            state = state | {"soil": soil}
        return state, rec

    def _seedlings(self, state, exp_n, floor, drv, f, p):
        """A year of the seedling stage: the year's young (exp_n) enter the lowest class, those past H0 leave as recruits.
        The ash pools in state["_ash"] (rates.ash_seed_pools) move with the ash seedlings, and come out as those that leave."""
        cfg = self.cfg
        full = exp_n.shape
        grow = get("growth", "optimum_times_reduction").fn
        wet = 1.0
        if cfg.seedling_wet is not None:
            wet, drv = self._seedling_wet(f, drv)
        _, r_site = grow(jnp.full(full, rates.H0, exp_n.dtype), jnp.ones(full, exp_n.dtype), drv, p, cfg.combine, cfg.light_curve, cfg.wet_combine)
        pace = jnp.clip(r_site * wet * rates.seedling_shade(floor[..., None], p["sd_shade"]), 0.0, 1.0)[..., None]
        bitten = jnp.clip(f.get("seedling_bitten", 0.0), 0.0, 1.0)
        pace = pace * (1 - bitten)
        on = jnp.isfinite(p["sd_years"])
        dh = rates.H0 / jnp.where(on, p["sd_years"], 1.0)[..., None] * pace * p["sd_pace"]
        if cfg.count_once in ("standing", "pine_four"):
            exp_n = exp_n * jnp.asarray(self._sd_enter, exp_n.dtype)
            bg = self._seedling_death
        else:
            bg = 0.0 if cfg.count_once is True else self._seedling_death * (1 - pace)
        lost = bg + jnp.clip(f.get("seedling_killed", 0.0), 0.0, 1.0)
        if cfg.seedling_flood == "hazard":
            lost = 1.0 - jnp.clip(1.0 - lost, 0.0, 1.0) * jnp.exp(-drv["_wet_hazard_raw"][..., None])
        elif cfg.seedling_flood == "gate":
            lost = 1.0 - jnp.clip(1.0 - lost, 0.0, 1.0) * drv["_wet_gate"][..., None]
        sdl, out = rates.seedling_step(state["sdl"], dh, lost)
        if "_ash" in state:  # the pools move as the ash seedlings they are the sums of
            ash_new = state["_ash"]
            t = list(self.taxa).index("ash")
            of = lambda x: jnp.broadcast_to(x, state["sdl"].shape)[..., t, None, :]  # noqa: E731
            young, ash_out = rates.seedling_step(state["ash_young"], of(dh), of(lost))
            enter = (exp_n[..., t, None, None] * ash_new).reshape(young.shape[:-1])
            state = state | {"ash_young": young.at[..., 0].add(enter).astype(state["ash_young"].dtype)}
            state = state | {"_ash": ash_out.reshape(ash_new.shape)}
        sdl = sdl.at[..., 0].add(exp_n)
        return jnp.where(on, out, exp_n), state | {"sdl": jnp.where(on[..., None], sdl, 0.0).astype(state["sdl"].dtype)}

    def _seedling_wet(self, f, drv):
        """Measured share of height growth by water depth for pine and birch (else 1), and the drivers with their f_wet out,
        so that wet ground is counted once."""
        full, dtype = drv["f_wet"].shape, drv["f_wet"].dtype
        d = rates.wet_capped(jnp.broadcast_to(f["water_depth"], full[:-1] + (12,)), range(4, 10)).mean(-1)[..., None]
        is_ = lambda k: jnp.asarray([n == k for n in self.taxa])  # noqa: E731
        rule = self.cfg.seedling_wet
        pine_key = {"steady": "pine_steady", "sown": "pine_sown", "sown_pine": "pine_sown"}.get(rule, "pine")
        pine = rates.seedling_wet(d, rates.SEEDLING_WET[pine_key])
        if rule in ("pine", "birch", "sown_pine"):
            mask = is_("birch" if rule == "birch" else "pine")
            curve = pine if rule != "birch" else rates.seedling_wet(d, rates.SEEDLING_WET["birch_paired"])
            return jnp.where(mask, curve, 1.0).astype(dtype), drv | {"f_wet": jnp.where(mask, 1.0, drv["f_wet"]).astype(dtype)}
        birch_rule = "paired" if rule in ("steady", "sown") else rule
        birch = pine if rule == "hard" else rates.seedling_wet(d, rates.SEEDLING_WET["birch_" + birch_rule])
        share = jnp.where(is_("pine"), pine, jnp.where(is_("birch"), birch, 1.0)).astype(dtype)
        return share, drv | {"f_wet": jnp.where(is_("pine") | is_("birch"), 1.0, drv["f_wet"]).astype(dtype)}

    def _enter_sizes(self, state, rec, gcell, seed, year, cls=None):
        """Recruits (..., C, T) into mean classes as ENTRY_SIZES equal parts at the quantile means of a normal of sd
        sapling_dbh_sd about D_REC, height H0; whole stems split by a shared random offset, so none are lost."""
        cfg, k = self.cfg, ENTRY_SIZES
        u = rng.uniform(self._eh(rng.cell_hash(gcell, seed, year, P_SAPLING_DBH), (self.T,), cls))
        cum = jnp.floor(rec[..., None] * jnp.arange(k + 1) / k + (u[..., None] if cfg.number == "whole" else 0.0))
        parts = jnp.diff(cum, axis=-1) if cfg.number == "whole" else jnp.broadcast_to(rec[..., None] / k, rec.shape + (k,))
        d_in = rates.D_REC + cfg.sapling_dbh_sd * jnp.asarray(ENTRY_Z)
        z_in = np.asarray(rates.D_REC + cfg.sapling_dbh_sd * np.asarray(ENTRY_Z))
        dest = np.stack([np.clip(np.searchsorted(e, z_in, side="right") - 1, 0, cfg.n_bins - 1) for e in self.d_edges])
        oh = jnp.asarray(np.eye(cfg.n_bins)[dest])  # (T, k, K)
        add = jnp.einsum("...ti,tik->...tk", parts, oh)
        n, h, d, sl = state["n"], state["h"], state["d"], state["slow"]
        tot = n + add
        div = jnp.where(tot > 0, tot, 1.0)
        d2 = (n * d ** 2 + jnp.einsum("...ti,tik->...tk", parts * d_in ** 2, oh)) / div
        return state | {"n": tot, "h": jnp.where(tot > 0, (n * h + add * rates.H0) / div, 0.0),
                        "d": jnp.where(tot > 0, jnp.sqrt(d2), 0.0), "slow": mix(n, sl, add, fresh(add))}

    def _merge(self, state, p, need):
        """Free at least need (..., C) slots by merging cohort pairs: same taxon and suppression state, adjacent in dbh,
        the smallest relative gap times pair leaf area first; disjoint pairs per pass. Stems, basal area kept."""
        h, n, pe, _ = self._elements(state, p)
        d = rates.stem_dbh(h, pe)
        la = n * self._forclim_leaf(state, h, n, pe, self.stand_area(state["frac"]))
        for _ in range(MERGE_PASSES):
            occ = n > 0
            sup = state["slow"] > 0
            g = lambda x: jnp.take_along_axis(x, o, -1)  # noqa: B023, E731
            o = jnp.argsort(d, -1)  # lexsort: dbh within suppression state within taxon, empty slots last
            o = jnp.take_along_axis(o, jnp.argsort(g(sup), -1, stable=True), -1)
            o = jnp.take_along_axis(o, jnp.argsort(g(jnp.where(occ, state["tx"], self.T)), -1, stable=True), -1)
            so, st_, sd_, sh, sn, sl, ss = g(occ), g(state["tx"]), g(d), g(h), g(n), g(la), g(state["slow"])
            nx = lambda x: jnp.concatenate([x[..., 1:], x[..., -1:]], -1)  # noqa: E731
            ok = so & nx(so) & (st_ == nx(st_)) & ((ss > 0) == (nx(ss) > 0))
            ok = ok.at[..., -1].set(False)
            score = jnp.where(ok, jnp.log(jnp.maximum(nx(sd_), 1e-3) / jnp.maximum(sd_, 1e-3)) * (sl + nx(sl)), jnp.inf)
            pv = jnp.concatenate([jnp.full_like(score[..., :1], jnp.inf), score[..., :-1]], -1)
            cand = ok & (score < pv) & (score <= nx(score))
            free = (n <= 0).sum(-1)
            short = jnp.maximum(need - free, 0)
            rk = jnp.argsort(jnp.argsort(jnp.where(cand, score, jnp.inf), -1), -1)
            take = cand & (rk < short[..., None])
            tn, tn2 = sn + nx(sn), nx(sn)
            div = jnp.where(tn > 0, tn, 1.0)
            dm = jnp.sqrt((sn * sd_ ** 2 + tn2 * nx(sd_) ** 2) / div)
            hm = (sn * sh + tn2 * nx(sh)) / div
            slm = (sn * ss + tn2 * nx(ss)) / div
            gone = jnp.concatenate([jnp.zeros_like(take[..., :1]), take[..., :-1]], -1)
            sn = jnp.where(take, tn, jnp.where(gone, 0.0, sn))
            sh, sd_ = jnp.where(take, hm, sh), jnp.where(take, dm, sd_)
            ss = jnp.where(take, slm, jnp.where(gone, 0.0, ss))
            sl = jnp.where(take, sl + nx(sl), jnp.where(gone, 0.0, sl))
            inv = jnp.argsort(o, -1)
            b = lambda x: jnp.take_along_axis(x, inv, -1)  # noqa: B023, E731
            n, h, d, la = b(sn), b(sh), b(sd_), b(sl)
            state = state | {"n": n, "h": jnp.where(n > 0, h, 0.0), "slow": b(ss)}
            state = state | {"d0": jnp.where(n > 0, d - rates.dbh(h, pe["h_max"]), 0.0)}
        return state

    def _place_cohorts(self, state, rec, floor, p, uu, gcell, seed, year, cls=None):
        """Recruits (..., C, T) as up to cohort_sizes cohorts per taxon (one under a floor darker than
        ENTRY_OPEN_FLOOR). Each taxon's stems are split over the slots it is granted, at the quantile midpoints of a
        normal of sd sapling_dbh_sd; parts that come to no stems leave their slot free."""
        cfg, k = self.cfg, self.cfg.cohort_sizes
        units = (rec >= 1) * jnp.where((floor >= ENTRY_OPEN_FLOOR)[..., None], float(k), 1.0)
        units = jnp.minimum(units, jnp.floor(rec))
        state = self._merge(state, p, units.sum(-1))
        u = rng.uniform(self._eh(rng.cell_hash(gcell, seed, year, P_SAPLING_DBH), (self.T,), cls))
        was_free = state["n"] <= 0
        state, _ = self._place(state, units, uu[..., 0], uu[..., 1:])
        new = was_free & (state["n"] > 0)
        oh = jax.nn.one_hot(state["tx"], self.T, dtype=rec.dtype) * new[..., None]
        granted = oh.sum(-2)  # (..., C, T)
        at = lambda x: jnp.take_along_axis(x, state["tx"], -1)  # noqa: E731  per-taxon (..., C, T) to slots
        j = jnp.take_along_axis(jnp.cumsum(oh, -2), state["tx"][..., None], -1)[..., 0] - 1
        gs, rs, us = at(granted), at(rec), at(u)
        gsafe = jnp.maximum(gs, 1.0)
        cnt = jnp.floor(rs * (j + 1) / gsafe + us) - jnp.floor(rs * j / gsafe + us)
        z = jax.scipy.special.ndtri(jnp.clip((j + 0.5) / gsafe, 1e-6, 1 - 1e-6))
        n = jnp.where(new, cnt, state["n"])
        d0 = jnp.where(new, self._d0_rec + cfg.sapling_dbh_sd * z, state["d0"])
        placed = self._per_taxon(state, jnp.where(new, cnt, 0.0))
        return state | {"n": n, "d0": jnp.where(n > 0, d0, 0.0), "slow": jnp.where(new, 0.0, state["slow"])}, placed

    def _place(self, state, rec, u=None, order=None):
        """Put whole recruits into free tree slots. When they outnumber the slots, the slots are shared
        among taxa by systematic sampling with the uniform u (..., C), taxa taken in the random order given by
        the uniforms order (..., C, T): each taxon gets the floor or ceiling of its proportional share.
        Without u, recruits beyond the free slots are lost in taxon order."""
        free = state["n"] <= 0
        rank = jnp.cumsum(free, -1) - 1
        cum = jnp.cumsum(rec, -1)  # (..., C, T)
        if u is not None:
            n_fr = free.sum(-1, keepdims=True).astype(cum.dtype)
            tot = cum[..., -1:]
            perm = jnp.argsort(order, -1)
            rp = jnp.take_along_axis(rec, perm, -1)
            scale = jnp.where(tot > n_fr, n_fr / jnp.maximum(tot, 1.0), 1.0)
            cp = jnp.floor(jnp.cumsum(rp, -1) * scale + u[..., None])
            got = jnp.diff(cp, axis=-1, prepend=jnp.zeros_like(cp[..., :1]))
            got = jnp.take_along_axis(got, jnp.argsort(perm, -1), -1)
            cum = jnp.where(tot > n_fr, jnp.cumsum(got, -1), cum)
        total = cum[..., -1:]
        t_of = (cum[..., None, :] <= rank[..., :, None]).sum(-1)
        new = free & (rank < total)
        tx = jnp.where(new, jnp.minimum(t_of, self.T - 1), state["tx"])
        n_free = free.sum(-1, keepdims=True)
        placed = jnp.diff(jnp.minimum(cum, n_free), axis=-1, prepend=0.0)
        return (
            state
            | {
                "tx": tx.astype(jnp.int32),
                "h": jnp.where(new, rates.H0, state["h"]),
                "n": jnp.where(new, 1.0, state["n"]),
                "slow": jnp.where(new, 0.0, state["slow"]),
            }
            | ({"d0": jnp.where(new, self._d0_rec, state["d0"])} if "d0" in state else {}),
            placed,
        )

    def _light_obs(self, state, h, n, pe, area, lay=None):
        light_mid, floor, _ = self._light(state, self._tau(state, h, n, pe, area), lay)
        L = self._spot_light(state, self._light_at(light_mid, h))
        first = jax.nn.one_hot(0, self.T, dtype=floor.dtype)
        open_at = (light_mid[..., rates.layer_of(jnp.asarray(GAP_H))] >= GAP_LIGHT).astype(floor.dtype)
        return [self._per_taxon(state, n * rates.crown_area(h, pe) * L), (area * floor)[..., None] * first,
                (area * open_at)[..., None] * first]

    def observe(self, state, p, rec, deaths, area, dense=None, seeds=None, deer=None, could=None, speak=None, capped=None, due=None, entry=None):
        """Raw sums per (..., C, T, len(RAW)) and stand area (..., C). deaths: per stand (..., C, T), all ("deaths") and
        by cause (CAUSES; a cause missing is zero). deer: deer() of the year; eaten, offered and grass per cell go in the
        first class's first taxon, bitten (the share of each tree's growth within reach browsed off) in the first class."""
        h, n, pe, _ = self._elements(state, p)
        st_n, st_ba, st_h, st_ca = self._per_taxon_many(state, [n, n * rates.basal_area(h, pe), n * h, n * rates.crown_area(h, pe)])
        cols = [
            st_n,
            st_ba,
            st_h,
            self._max_per_taxon(state, jnp.where(n > 0, h, 0.0)),
            st_ca,
            rec,
            deaths["deaths"],
        ] + [deaths.get(c, jnp.zeros_like(deaths["deaths"])) for c in CAUSES]
        cols.append(jnp.zeros_like(rec) if seeds is None else seeds)
        cols.append(jnp.zeros_like(rec) if could is None else could)
        cols += self._light_obs(state, h, n, pe, area, dense) if self.cfg.observe_light else [jnp.zeros_like(rec)] * 3
        if deer is None or dense is not None:
            cols += [jnp.zeros_like(rec)] * 4
        else:
            one = jax.nn.one_hot(0, self.C, dtype=rec.dtype)[:, None] * jax.nn.one_hot(0, self.T, dtype=rec.dtype)
            cols += [deer[k][..., None, None] * one for k in ("eaten", "offered", "grass")]
            cols.append(deer["browse_lost"] * jax.nn.one_hot(0, self.C, dtype=rec.dtype)[:, None])
        cols.append(jnp.zeros_like(rec) if capped is None else capped.astype(rec.dtype))  # stand area where counted entry sits at its cap
        cols.append(jnp.zeros_like(rec) if due is None else due.astype(rec.dtype))
        cols += [jnp.zeros_like(rec) if entry is None else entry[..., i].astype(rec.dtype) for i in range(len(ENTRY))]
        raw = jnp.stack(cols, -1)
        if speak is not None:  # a patch's sums for the ground it stands for; the tallest tree is not a sum
            keep = np.isin(np.arange(len(RAW)), [RAW.index(k) for k in ("hmax", "eaten", "offered", "grass", "bitten")])
            raw = raw * jnp.where(jnp.asarray(keep), 1.0, speak[..., None, None])
            area = area * speak
        if dense is not None:
            raw, area = dense(raw), dense.area
            if deer is not None:
                cells = int(np.prod(dense.lead))
                put = lambda x: jnp.zeros((cells,) + x.shape[1:], x.dtype).at[dense.cell].set(x).reshape(dense.lead + x.shape[1:])  # noqa: E731
                for k in ("eaten", "offered", "grass"):
                    raw = raw.at[..., 0, 0, RAW.index(k)].set(put(deer[k]))
                raw = raw.at[..., 0, :, RAW.index("bitten")].set(put(deer["browse_lost"][:, 0]))
        if self.cfg.observe != "stand":  # reduce a materialised array, so the compact step sums alike
            raw = jax.lax.optimization_barrier(raw)
        return reduce_obs(raw, area, self.cfg.observe, tiled=self.cfg.tiles)

    def _sheltered(self, f):
        return self.cfg.gales and "storm" in self.cfg.disturbance and "gust" in f

    def step(self, state, f, year, p, seed, gcell):
        p = self.live(p)
        gone = None
        if "site_fraction" in f and self.cfg.representation == "individuals" and self.cfg.patch_m2 is not None:
            # gained ground comes in bare: each of a gaining class's trees stays with chance old over new ground, so the trees
            # it tells stay on average; trees on ground lost are told as flood deaths on the stands that gained it, as classes carry them over
            f_old, f_new = state["frac"], f["site_fraction"]
            gain, loss = jnp.maximum(f_new - f_old, 0.0), jnp.maximum(f_old - f_new, 0.0)
            lost = (self._per_taxon(state, state["n"]) * loss[..., None]).sum(-2) * self.cell_area / self.cfg.patch_m2
            to = gain / jnp.maximum(gain.sum(-1, keepdims=True), 1e-12)
            spk = self.speaks(f_new)
            if self.cfg.dead_wood:
                h, n, pe, _ = self._elements(state, p)
                v = self._wood_volume(state, n, h, pe)
                pool = (v * self.speaks(loss)[..., None, None]).sum(-3, keepdims=True)
                drowned = pool * (to / jnp.where(spk > 0, spk, 1.0))[..., None, None]
            gone = lost[..., None, :] * to[..., None] / jnp.where(spk > 0, spk, 1.0)[..., None]
            keep = jnp.where((gain > 0) & (f_new > 0), f_old / jnp.where(f_new > 0, f_new, 1.0), 1.0)
            u = rng.uniform(self._eh(rng.cell_hash(gcell, seed, year, P_GAIN), state["n"].shape[-1:], None, slots=True))
            state = state | {"n": jnp.where(u < keep[..., None], state["n"], 0.0)}  # whole trees leave by chance, no slivers
        if "site_fraction" in f:  # a transfer with no change in fractions is the identity
            old_frac = state["frac"]
            moved = jnp.any(f["site_fraction"] != old_frac)
            state = jax.lax.cond(moved, lambda s: self.transfer(s, f["site_fraction"], gcell, seed, year),
                                 lambda s: s | {"frac": f["site_fraction"]}, state)
            # no trees on treeless ground or on a class with no area left
            keep = (1 - self.treeless) * (state["frac"] > 0)
            tail = (None, None) if self.cfg.representation == "bins" else (None,)
            retained = state["n"] * keep[(Ellipsis,) + tail]
            if self.cfg.dead_wood and gone is None:  # patch losses were already charged above
                h, n, pe, _ = self._elements(state, p)
                removed = n - retained
                gone = self._per_taxon(state, removed)
                drowned = self._wood_volume(state, removed, h, pe)
                if self.cfg.representation == "individuals":
                    # Unlike bins, slots stayed in the vanished class. Report them on the gained ground.
                    gain = jnp.maximum(state["frac"] - old_frac, 0)
                    total = gain.sum(-1, keepdims=True)
                    to = gain / jnp.where(total > 0, total, 1)
                    gone = gone.sum(-2, keepdims=True) * to[..., None]
                    drowned = drowned.sum(-3, keepdims=True) * to[..., None, None]
            state = state | {"n": retained}
        if self._sheltered(f):
            f = f | {"h_nb": self.neighbour_canopy(state, p)}
        state, f, deer = self._browse(state, f, p)
        state, seeds_t, floor, drv, deaths, area = self.phase_a(state, f, p, year, seed, gcell)
        if gone is not None:
            if self.cfg.dead_wood:
                state = state | {"standing": state["standing"] + drowned}
            deaths = deaths | {"deaths": deaths["deaths"] + gone, "flood": deaths.get("flood", jnp.zeros_like(gone)) + gone}
        est = None
        if self.cfg.ground_layer != "off" and self.cfg.ground_step == "months":
            state, est = state | {"gl_floor": floor}, state["gl_est"]
        elif self.cfg.ground_layer != "off":
            state, est = self._ground(state, f, floor, p, gcell, seed, year)
        sp = None if self.cfg.patch_m2 is None else self.speaks(state["frac"])
        seeds_cell = seeds_t if sp is None else seeds_t * sp[..., None]
        area_cell = area if sp is None else area * sp
        dens = self.seed_density(seeds_cell, area_cell, tiled=self.cfg.tiles)
        if self.K is not None and self.K_jay is not None:
            dens = dens + self.directed_bird_density(seeds_cell, self.jay_share, self.K_jay, floor, area_cell)
        if self.K is not None and self.K_rook is not None:  # rooks bury in the open
            if self.cfg.bird_target == "uniform":
                dens = dens + self.rook_density(seeds_cell) * floor[..., None]
            else:
                dens = dens + self.directed_bird_density(seeds_cell, self.rook_share, self.K_rook, floor, area_cell)
        home = dens
        rain = self.cfg.seed_rain
        if self.cfg.seed_rain_years is not None:
            rain = rain * (year < self.cfg.seed_rain_years)
        dens = dens + rain
        if "seed_in" in f:  # seed from outside the domain, per cell and taxon
            dens = dens + f["seed_in"][..., None, :]
        if "seed_near" in f:  # neighbour blocks' seed, set only in years this cell's own climate lets it set
            dens = dens + f["seed_near"][..., None, :] * drv["seed_ok"]
        if "seed_near_rook" in f:  # and what neighbour blocks' rooks bury, in the open
            dens = dens + f["seed_near_rook"][..., None, :] * drv["seed_ok"] * floor[..., None]
        if self.cfg.ash_inherit is not None:
            state = state | {"_ash": self._ash_landing(state["_ash"], home, dens, area if sp is None else area * sp)}
        state, rec = self.phase_b(state, dens, floor, drv, f, p, year, seed, gcell, area, est=est)
        capped, due, entry = state.get("_capped"), state.get("_due"), state.get("_entry")
        state = {k: v for k, v in state.items() if k not in ("_capped", "_due", "_entry")}
        if deer is not None:
            state = state | {"rec_last": rec}
        return state, self.observe(state, p, rec, deaths, area, seeds=seeds_t, deer=deer, could=deaths["could"], speak=sp, capped=capped, due=due, entry=entry)

    def _shelter(self, state, f, p, lay=None):
        """Bites moved off bramble-sheltered stands onto open ones in the same cell, the cell's offer-weighted share kept."""
        s = browse.SHELTER[self.cfg.browse_shelter]
        h, n, pe, _ = self._elements(state, p)
        frac = state["frac"]
        if lay is None:
            tot = lambda x: x.sum(-1, keepdims=True)  # noqa: E731
        else:
            tot = lambda x: jax.ops.segment_sum(x[:, 0], lay.cell, num_segments=int(np.prod(lay.lead)))[lay.cell][:, None]  # noqa: E731
        area = jnp.maximum(self.stand_area(frac), 1e-9)
        per_ha = 1e4 / area[..., None]
        seedlings = state["rec_last"] * browse.SEEDLING_YEARS * per_ha if "rec_last" in state else 0.0
        on = browse.offer(n * per_ha[..., None], rates.stem_dbh(h, pe), h, seedlings, self.cfg.browse_h, xp=jnp)
        on = on.sum(-1) if on.ndim > frac.ndim else on
        land = frac * (1 - self._cw(self.treeless, None if lay is None else lay.cls)) * on
        w = 1 - s * jnp.clip(jnp.broadcast_to(f["bramble_cover"], frac.shape), 0, 1)
        held = tot(land)
        r = jnp.where(held > 0, w / jnp.maximum(tot(w * land) / jnp.where(held > 0, held, 1.0), 1e-9), 1.0)  # (..., C): 1 where nothing is sheltered or offered
        b = jnp.clip(f["browse_lost"], 0, 1)
        r = r if b.ndim == r.ndim else r[..., None]
        b2 = jnp.clip(b * r, 0, 1)
        e0, e1 = browse.effect(b, xp=jnp), browse.effect(b2, xp=jnp)
        out = {"browse_lost": b2, "browsed": jnp.where(b > 0, f["browsed"] * b2 / jnp.where(b > 0, b, 1.0), 0.0) if "browsed" in f else e1["browsed"]}
        if "est_scale" in f:
            out["est_scale"] = f["est_scale"] * e1["est_scale"] / jnp.maximum(e0["est_scale"], 1e-9)
        return f | out

    def _browse(self, state, f, p, lay=None):
        self._need(f)
        if self.cfg.browse_shelter != "none" and "browse_lost" in f:
            f = self._shelter(state, f, p, lay)
        if self.cfg.browse == "off":
            return state, f, None
        deer = self.deer(state, f, p, lay)
        f = f | {k: deer[k] for k in ("browsed", "browse_lost")} | {"est_scale": deer["est_scale"] * f["est_scale"] if "est_scale" in f else deer["est_scale"]}
        if "bramble_bitten" in deer:
            kb = list(self.gl_names).index("bramble")
            live = state["gl_live"]
            state = state | {"gl_live": live.at[..., kb].multiply(1 - deer["bramble_bitten"][..., None])}
        return state, f, deer

    def deer(self, state, f, p, lay=None):
        """A year's browsing by a held herd on each cell, from the stands at the top of the year: wights' browse.taken,
        split among trees, and its effect, the same for every stand of a cell. All per ha of land (water left out).
        Returns forcing (..., C, T) browsed, browse_lost, est_scale, and per cell eaten, offered (kg/ha of land) and known.
        lay: compact stands (S, 1, ...); a cell's sums are then taken over its stands, and per-cell values come per stand (S,)."""
        h, n, pe, _ = self._elements(state, p)
        frac = state["frac"]
        if lay is None:
            tot = lambda x: x.sum(frac.ndim - 1)  # noqa: E731
        else:
            cells = int(np.prod(lay.lead))
            tot = lambda x: jax.ops.segment_sum(x[:, 0], lay.cell, num_segments=cells)[lay.cell]  # noqa: E731
        area = jnp.maximum(self.stand_area(frac), 1e-9)
        land_c = frac * (1 - self._cw(self.treeless, None if lay is None else lay.cls))  # (..., C)
        land = jnp.maximum(tot(land_c), 1e-9)
        per_ha = 1e4 / area[..., None]
        d = rates.stem_dbh(h, pe)
        seedlings = state["rec_last"] * browse.SEEDLING_YEARS * per_ha
        on_c = browse.offer(n * per_ha[..., None], d, h, seedlings, self.cfg.browse_h, xp=jnp)  # (..., C, T)
        on = tot(on_c * land_c[..., None]) / land[..., None]  # (..., T) per ha of land
        crown_c = jnp.minimum(self._per_taxon(state, n * rates.crown_area(h, pe)).sum(-1) / area, 1.0)
        crowns = tot(crown_c * land_c) / land
        if self.cfg.ground_layer != "off":
            fields, kinds = list(self.cfg.ground_fields), list(self.gl_names)
            gm = state["gl_month"][..., kinds.index("grass"), :, :]  # (..., C, 12, F)
            grown = gm[..., fields.index("growth")].sum(-1)
            cover = gm[..., fields.index("cover")].mean(-1)
            under = crown_c * land_c
            floor = tot(grown * under) / jnp.maximum(tot(under), 1e-9)
            grass_c = cover * (1 - crown_c)
        else:
            wet = jnp.broadcast_to(self._wetness(f, None if lay is None else lay.cls)[..., 0], frac.shape)
            base = jnp.asarray(f.get("base_status", 0.5))
            base = jnp.broadcast_to(base[..., None] if base.ndim == frac.ndim - 1 else base, frac.shape)
            floor = jnp.zeros_like(land)
            grass_c = (1 - wet) * base * (1 - crown_c)
        grass = tot(grass_c * land_c) / land
        deer = jnp.broadcast_to(f["deer"], land.shape)
        grass_round = f.get("grass_round", grass)
        out = {}
        if self.cfg.browse_bramble == "counted" and self.cfg.ground_layer != "off" and "bramble" in self.gl_names:
            kb = list(self.gl_names).index("bramble")
            bram = tot(state["gl_live"][..., kb] * land_c) / land  # all of it within reach (under 1 m, balandier2013)
            eaten = browse.taken(deer, browse.counted(on.sum(-1), bram, xp=jnp), crowns, floor, grass, grass_round,
                                 browse.HELD[self.cfg.browse], xp=jnp)
            both = browse.split(eaten, jnp.concatenate([on, bram[..., None]], -1),
                                jnp.concatenate([self.browse_choice, jnp.ones(1)]), xp=jnp)
            bitten, out = both[..., :-1], {"bramble_bitten": both[..., -1]}
        else:
            eaten = browse.taken(deer, on.sum(-1), crowns, floor, grass, grass_round, browse.HELD[self.cfg.browse], xp=jnp)
            bitten = browse.split(eaten, on, self.browse_choice, xp=jnp)
        eff = browse.effect(bitten, xp=jnp)
        cell = lambda x: jnp.broadcast_to(x[..., None, :], frac.shape + (self.T,))  # noqa: E731
        return {"browsed": cell(eff["browsed"]), "browse_lost": cell(eff["browse_lost"]), "est_scale": cell(eff["est_scale"]),
                "eaten": eaten, "offered": on.sum(-1), "grass": grass, "browse_known": browse.known(grass_round)} | out

    def step_compact(self, state, f, year, p, seed, lay, grid_cells=None):
        """step() on the stands that can hold trees, gathered to (S, 1, ...) by lay (a Layout). Fractions
        must not change; draws are keyed by each stand's cell and class, so results equal step()'s."""
        p = self.live(p)
        cls = lay.cls
        if self._sheltered(f):
            f = f | {"h_nb": self.neighbour_canopy(state, p, lay)}
        state, f, deer = self._browse(state, f, p, lay)
        state, seeds_t, floor, drv, deaths, area = self.phase_a(state, f, p, year, seed, lay.gcell, cls, lay=lay, grid_cells=grid_cells)
        est = None
        if self.cfg.ground_layer != "off" and self.cfg.ground_step == "months":
            state, est = state | {"gl_floor": floor}, state["gl_est"]
        elif self.cfg.ground_layer != "off":
            state, est = self._ground(state, f, floor, p, lay.gcell, seed, year, cls)
        sp = None if self.cfg.patch_m2 is None else self.speaks(state["frac"])
        seeds_dense = lay(seeds_t if sp is None else seeds_t * sp[..., None])
        dens = lay.gather(self.seed_density(seeds_dense, lay.area, tiled=self.cfg.tiles))
        if self.K is not None and self.K_jay is not None:
            dens = dens + lay.gather(self.directed_bird_density(seeds_dense, self.jay_share, self.K_jay, lay(floor), lay.area))
        if self.K is not None and self.K_rook is not None:
            if self.cfg.bird_target == "uniform":
                dens = dens + lay.gather(self.rook_density(seeds_dense)) * floor[..., None]
            else:
                dens = dens + lay.gather(self.directed_bird_density(seeds_dense, self.rook_share, self.K_rook, lay(floor), lay.area))
        home = dens
        rain = self.cfg.seed_rain
        if self.cfg.seed_rain_years is not None:
            rain = rain * (year < self.cfg.seed_rain_years)
        dens = dens + rain
        if "seed_in" in f:
            dens = dens + f["seed_in"][:, None, :]
        if "seed_near" in f:
            dens = dens + f["seed_near"][:, None, :] * drv["seed_ok"]
        if "seed_near_rook" in f:
            dens = dens + f["seed_near_rook"][:, None, :] * drv["seed_ok"] * floor[..., None]
        if self.cfg.ash_inherit is not None:
            state = state | {"_ash": self._ash_landing(state["_ash"], home, dens, lay.area, lay)}
        state, rec = self.phase_b(state, dens, floor, drv, f, p, year, seed, lay.gcell, area, cls, est=est)
        capped, due, entry = state.get("_capped"), state.get("_due"), state.get("_entry")
        state = {k: v for k, v in state.items() if k not in ("_capped", "_due", "_entry")}
        if deer is not None:
            state = state | {"rec_last": rec}
        return state, self.observe(state, p, rec, deaths, area, dense=lay, seeds=seeds_t, deer=deer, could=deaths["could"], speak=sp, capped=capped, due=due, entry=entry)


@jax.tree_util.register_pytree_node_class
class Layout:
    """The stands with area that are not treeless, as flat indices into lead + (C,). A pytree, so a compiled step
    taking it as an argument serves every layout of the same size."""

    def __init__(self, frac, treeless, gcell, bucket: int = 0):
        """bucket: pad the stand count up to a multiple of it with stands that hold nothing, so layouts of
        similar size share one compiled step."""
        frac = np.asarray(frac)
        self.lead, self.C = frac.shape[:-1], frac.shape[-1]
        on = (frac > 0) & (np.asarray(treeless) == 0)
        self.flat = np.flatnonzero(on.ravel())
        off = np.flatnonzero((frac == 0).ravel())
        if bucket and len(off):
            n = min(-(-len(self.flat) // bucket) * bucket - len(self.flat), len(off))
            self.flat = np.sort(np.concatenate([self.flat, off[:n]]))
        self.S = len(self.flat)
        cell, c = np.divmod(self.flat, self.C)
        self.cell = jnp.asarray(cell)
        self.cls = jnp.asarray(c[:, None], jnp.int32)
        self.idx = jnp.asarray(self.flat)
        self.gcell = jnp.asarray(np.asarray(gcell).reshape(-1)[cell])
        self.area = None  # set by the runner: dense stand area lead + (C,)

    def tree_flatten(self):
        return (self.idx, self.cell, self.cls, self.gcell, self.area), (self.lead, self.C, self.S)

    @classmethod
    def tree_unflatten(cls, aux, children):
        lay = object.__new__(cls)
        lay.idx, lay.cell, lay.cls, lay.gcell, lay.area = children
        lay.lead, lay.C, lay.S = aux
        lay.flat = None
        return lay

    def __call__(self, x):
        """Compact (S, 1, ...) -> dense lead + (C, ...), zero elsewhere."""
        tail = x.shape[2:]
        out = jnp.zeros((int(np.prod(self.lead)) * self.C,) + tail, x.dtype).at[self.idx].set(x[:, 0])
        return out.reshape(self.lead + (self.C,) + tail)

    def gather(self, x):
        """Dense lead + (C, ...) -> compact (S, 1, ...)."""
        tail = x.shape[len(self.lead) + 1 :]
        return x.reshape((-1,) + tail)[self.idx][:, None]

    def gather_cell(self, x):
        """Per-cell lead + (...) -> (S, ...)."""
        tail = x.shape[len(self.lead) :]
        return x.reshape((-1,) + tail)[self.cell]


def reduce_obs(raw, area, level, tiled=None):
    """Aggregate raw sums. stand: as is; row: over x and classes per grid row; domain: all."""
    if tiled is not None and level != "stand":
        from .spatial import untile

        raw = untile(raw, *tiled, axis=raw.ndim - 6)  # (..., tiles, th, tw, C, T, R)
        area = untile(area, *tiled, axis=area.ndim - 4)  # (..., tiles, th, tw, C)
    if level == "stand":
        return raw, area
    hmax_i = RAW.index("hmax")

    def red(x, axes, how):
        return x.max(axes) if how == "max" else x.sum(axes)

    axes_raw = (-4, -3) if level == "row" else (-5, -4, -3)
    axes_area = (-2, -1) if level == "row" else (-3, -2, -1)
    summed = raw.sum(axes_raw)
    mx = raw[..., hmax_i].max(tuple(a + 1 for a in axes_raw))
    summed = summed.at[..., hmax_i].set(mx)
    return summed, area.sum(axes_area)


def bucket_moisture(pr, pet, awc, demand):
    """The ground's monthly bucket with a canopy demand per stand. pr, pet: (..., 12) per cell;
    awc: (...) per cell; demand: (..., C). Returns AET/PET per stand (..., C)."""
    from ..ground.synthetic import BUCKET_RELEASE

    w = jnp.broadcast_to(awc[..., None], demand.shape)
    cap = w
    aet_s = jnp.zeros_like(w)
    pet_s = jnp.zeros_like(w)
    for m in range(12):
        d = demand * pet[..., m, None]
        aet = jnp.minimum(pr[..., m, None] + BUCKET_RELEASE * w, d)
        w = jnp.minimum(w + pr[..., m, None] - aet, cap)
        aet_s = aet_s + aet
        pet_s = pet_s + d
    return jnp.where(pet_s > 0, aet_s / jnp.maximum(pet_s, 1e-9), 1.0)
