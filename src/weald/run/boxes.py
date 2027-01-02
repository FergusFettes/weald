"""'boxes': every ruling for box runs in one place (orch 4c4dbbf1). A run names the preset, its hash, each end, and only what it
changes; an end not named raises, and so does a change to a setting the preset does not hold.

Trees counted as palimpsest's today (crowded crowns, hazel's stool, counted young, the drought line), with: single trees, one
stand a cell; a shared shift in log load per stand in place of clearing; entry by seed (counted_young, no cap, count_once, ground
refs counted); elm on lime's crown line; the seedling stage with pine's hold pace; the tree line (exposure height, ESC warmth
and wind, no floor); birch's leaf as measured. Bracken's mend is the ground layer's own and needs no setting."""
import hashlib
import json

from ..processes.rates import (
    DISEASES,
    YOUNG_BY_SEED,
    YOUNG_BY_SEED_AS,
    YOUNG_LOW_ONLY,
    YOUNG_MIDDLE,
)

BOXES = dict(
    crowns="crowded", leaf_crown=(("hazel", 16.6),), crown_elm="lime", crown_hazel_cm2=19.0,
    young_light="counted", young_p0=0.05, young_m=10.0, young_k="today", young_hazel_l0=0.026, young_hazel_seed=0.05,
    mortality=("background_max_age", "slow_growth_forclim", "cold_dieback", "flood_stress", "shade_young"),
    drought_form="line", drought_end="hard", drought_keep=("alder",), growth_budget="light",
    patch_m2=900.0, slots=1536, vigour_sd=0.1, dispersal="two_dt", support_m=1500.0,
    disturbance="storm", storm_rule="gales", storm_spread=0.15,  # prior: leave 0.20 log SD between trees (0.15² + 0.20² = GALES_SIGMA²)
    establishment="counted_young", entry_cap="none", count_once=True, entry_ground_ref="counted",
    seedling_stage=True, seedling_pace="hold",
    exposure_height=True, esc_climate=True, esc_floor=False,
    leaf_stem="forrester2017_birch",  # birch's measured leaf, no other kind's (experiments/birch_leaf.yaml)
)
REP = "individuals"
BOG = {"thin": dict(wet_slope="hard", wet_slope_guess=0.3, wet_slope_guess_fed=0.1), "none": {}}  # thin: guessed wet input for pine and birch, inside the square root in forclim-like, on very poor ground and off it; none: no tree lives on it
ENDS = {"young_end": ("low", "high", "middle"), "seedling_end": ("hill", "lowland"), "bog": tuple(BOG)}
YOUNG_MAIN = "middle"  # the main case; low and high are its range (not lime's: its middle, a guess, is under both). A run still names its own: boxes() has no default
TRIED = ("pine_local", "seedling_wet", "seedling_death", "resprout", "sprout_taxa", "sprout_rates", "drought_b", "side_light", "side_b", "side_ground", "light_spots", "light_spots_keep", "poor_peat_entry", "young_shade", "young_beech", "shade_death", "young_oak", "light_foot")  # off in the preset; a building run may turn one on under changes
GROUND = ("drought_slopes",)  # the ground's own: the evaporation its drought index is worked on
OPEN = ("disease_arrival", "ash_inherit", "edges", "climate", "light_even", "number", "seed_rain", "observe", "observe_entry", "observe_due", "chunk", "compact", "live_pool", "fit_slots")  # how a box is run, not what grows in it
YOUNG = {"ends": YOUNG_BY_SEED, "middle": YOUNG_MIDDLE, "as": YOUNG_BY_SEED_AS, "low_only": YOUNG_LOW_ONLY}


def fingerprint(young=YOUNG):
    """The preset's name: its settings, its ends and the young numbers behind them. Names up to c9e2930c left the young numbers out."""
    return hashlib.sha1(json.dumps({"boxes": BOXES, "ends": ENDS, "bog": BOG, "young": young}, sort_keys=True, default=str).encode()).hexdigest()[:8]


HASH = fingerprint()


def boxes(young_end=None, seedling_end=None, bog=None, drought_slopes=None, changes=None, disease=None, **open_):
    """Settings for a box run and its one-line name. changes: settings the preset holds, changed on purpose and named. disease: low |
    high for a run from today on, elm disease and ash dieback both; None for a run of the past.

    Treat storm losses as exploratory. The default gales misses the 1987 stand mark
    (43.3 points against 13.9), as does changes={"storm_rule": "gales_interior"}
    (22.2 points). The fitted gales_pulse reaches 13.3 but leaves too little oak
    in repeated storms (experiments/storm_pulse.yaml). The gales_roots rule reaches 13.25
    by fitting the pulse to these same storms and treating first pine root damage as fatal (experiments/storm_roots.yaml).
    Both pulse rules count sway twice, so use them only for sensitivity runs.
    At spread 0.15, changes={"storm_rule": "gales_edge"} reaches 13.62 with sway counted once.
    Both storms set the gap probabilities. The fit misses both wind bounds (experiments/gale_shared.yaml).
    See paper/gaps.md, gap 19, before drawing conclusions about disturbance."""
    ends = {"young_end": young_end, "seedling_end": seedling_end, "bog": bog}
    for k, v in ends.items():
        if v not in ENDS[k]:
            raise ValueError(f"boxes: name {k}, one of {ENDS[k]}, not {v!r}")
    if drought_slopes is None:
        raise ValueError("boxes: name drought_slopes, the ground's evaporation (its pet_form)")
    if bad := sorted(set(open_) - set(OPEN)):
        raise ValueError(f"boxes: {bad} are not how a box is run; a change to what grows goes in changes, and only a setting the preset holds")
    changes = dict(changes or {})
    if bad := sorted(set(changes) - set(BOXES) - set(ENDS) - set(BOG["thin"]) - set(TRIED)):
        raise ValueError(f"boxes: {bad} not in the preset; add it to the preset by ruling, not to one run")
    if bad := sorted(set(changes) & set(ENDS)):
        raise ValueError(f"boxes: {bad} are ends: name them as arguments")
    cfg = BOXES | BOG[bog] | {"young_end": young_end, "seedling_end": seedling_end, "drought_slopes": drought_slopes} | changes | open_
    if disease is not None:
        cfg |= {"disease": disease, "mortality": (*cfg["mortality"], *DISEASES)}
    name = f"weald preset: boxes@{HASH} young_end={young_end} seedling_end={seedling_end} bog={bog}" + (f" disease={disease}" if disease else "") + (f" changes={changes}" if changes else "")
    if cfg.get("disease_arrival") is not None:
        name += f" arrival={cfg['disease_arrival']}"
    if cfg.get("ash_inherit") is not None:
        name += f" ash_inherit={cfg['ash_inherit']}"
    return cfg, name
