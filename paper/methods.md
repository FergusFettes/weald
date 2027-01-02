# weald: a forest dynamics library

## Introduction

**Trees compete for light, and the winners decide what a wood becomes.** Forest models have followed this for fifty years. They grow many small patches of trees, slow each tree down for shade, cold and drought, let some die and let seedlings fill the gaps. weald belongs to that family, and takes most of its rules from one member of it, ForClim.

**Those models share a weakness: it is hard to tell which rules matter.** Each has settled on one way to slow growth, one way to count trees and one measure of drought. A result may come from the forest or from the choice. weald keeps several choices side by side, runs them on the same ground and weather, and measures how far apart they land. It can follow every tree, or count trees in height classes, and both call the same rate functions for growth and death.

**weald grows trees; it does not make the ground.** Soil, water and weather come in through one narrow interface, from simple made-up landscapes or from wold, a separate model of British ground. Either can be replaced without touching the trees.

**It is not tied to one country.** Trees are a table of traits, and ground is whatever comes through the interface, so other species and other soils are new data, not new code. So far it has been given only British trees and tested mostly on British ground, because that is where our questions are: what a restored wood might become, and how Britain's forests changed after the last ice age. Elsewhere it is untested. Animals and people are left out, though both shape real woods, and the model has places for them to act.

**It cannot yet predict a real wood.** Over fifty years in 17 Scottish pinewoods it did no better than assuming nothing would change. In old forest, three quarters or more of its trunk area sits in trees that have reached a fixed largest width, so an assumed number sets how dense its forests become.

## Method

The description follows the ODD protocol (Grimm et al. 2020, *JASSS* 23(2):7, and its supplement S1): sections 1–7
are its seven elements, in order, and section 8 covers verification, evaluation, sensitivity and limits. Rule, constant
and trait tables are generated from weald's provenance records (`paper/tables/forclim-like/`); every function,
number and table of the code, with how its source was read, is in `paper/tables/`.

## 1. Purpose and patterns

**Purpose.** weald simulates which trees grow where, and how a wood's make-up changes over decades to centuries,
given climate and ground. Taxa are a table of traits and ground arrives through an interface, so the model is not tied
to a region. Its first taxon library is British (`british15`), its first real ground is wold's Britain, and the
patterns below, mostly British, are the tests so far; outside them it is untested, and some code still assumes
north-west Europe (GAP 10). It answers questions of the form: on this ground, under this climate, which taxa
hold the canopy, at what basal area and stem density, and how does that change when climate, ground or seed supply
change? It is a library rather than an application. One code path runs a single stand, a small designed landscape or a
grid cut from a real one.

Its higher-level purpose is explanation and comparison, not forecasting a particular wood. The same processes can be
represented in more than one way: height classes against whole trees, different growth combinations, different
drought indices. weald runs the alternatives over the same inputs and measures how far the results differ. A difference
is reported as a result.

**What it must not be used for, in this version:**
- Predicting the future of a named stand or plot. A practice run on 17 Scottish pinewoods did no better than "nothing
  changes" (section 8.2).
- Management. Felling, planting of non-native conifers, browsing and fencing are not modelled processes. Browsing has
  hooks (section 7.15) but no browsing model.
- Soil chemistry, nutrients, or any feedback from trees to soil other than crown cover.
- Floodplain and riverbank woodland as a calibrated result. The flood and scour values on those habitats are priors
  (GAP 4).

**Patterns.** weald is judged against the following. Each is qualitative or a range, and each names its basis in
`weald/bench/patterns.py` or the bench suite that tests it.
1. **Closed forest in lowland Britain.** At 550–700 mm of rain and 8–11 °C on 1 m of soil, basal area is at least
   20 m²/ha. This is the lowest shifting-mosaic bound in Huber 2019, Table S7 (Sion).
2. **Temperate mesic stand.** At the mesic probe (9 °C, 850 mm), basal area is 30–50 m²/ha (Huber 2019 ch. 3,
   Table S7 p. 191, Basel, shifting-mosaic range). Stems over 1.3 m are 200–3000/ha and top height is 25–45 m (both
   priors). A mid- or late-successional broadleaf leads.
3. **Cold end.** At the cold end of the gradient a pioneer leads: birch, pine, juniper or willow.
4. **Warm dry end.** A drought-tolerant taxon leads: pine, oak, juniper or birch.
5. **Self-thinning.** In an even-aged stand, log stems against log quadratic mean diameter falls with a slope near
   Reineke's −1.605, within 0.5.
6. **Representations agree where they should.** Height bins and whole trees are run on the same sites, and the
   difference between them is reported with its seed-to-seed spread. Under nonlinear competition they need not be equal.
7. **Real ground.** On the 10 km Humber squares cut from wold, riverbank habitats hold riparian taxa such as white willow.
   This is an expectation, not a sourced range; it is partly met (section 8.2).
8. **Real stands, as description only.** The open Scottish pinewoods, 1971 to 2018–22 (section 8.2).

Patterns 1–6 are synthetic benchmarks; 7–8 use real ground and real stands.

## 2. Entities, state variables and scales

**Entities.**
- **Cell.** A square of side $\Delta$ metres on a regular grid. A cell holds no trees itself; it carries climate and
  ground.
- **Site class (habitat).** Within a cell, ground is split into named classes. The default set is dry, moist, wet,
  peat and open water. A ground may name its own, such as riverbank or floodplain. Each class covers a fraction of the
  cell.
- **Stand.** One cell and one class. Trees live in stands. All processes except seed dispersal act within one stand.
- **Trees.** Held in one of two representations, chosen per run:
  - *individuals*: a fixed number of slots per stand (default 256). Each slot holds one tree or is empty.
  - *bins*: stems counted per taxon in diameter classes (default 40, 1.27–200 cm), each class carrying its stems'
    mean height. The preset `weald-height` uses fixed height classes instead (section 7.5).
- **Taxon.** A set of traits, not an entity with state. Any library of taxa can be supplied. The default and so far
  only library, `british15`, holds fifteen British taxa: birch, pine, hazel, oak, elm, alder, lime, ash, beech, willow,
  juniper, aspen, yew, holly and rowan.
- **Ground.** An external object that supplies fields through a three-call interface (section 6, section 7.16). It is
  not part of weald's state.

Cells, classes and stands are the spatial units. Trees are the only units that grow, die and reproduce. Animals,
pests, fire and people are not represented; their slots exist in the recipe format but are empty.

**State variables.**

| Entity | Variable | Meaning | Unit | Type and range | Dynamic? |
|---|---|---|---|---|---|
| tree slot (individuals) | $h$ | height | m | float, 0 when empty; ≥ $H_0$ = 1.3 when alive | yes |
| tree slot | $n$ | alive | – | 0 or 1 | yes |
| tree slot | $\tau$ (`tx`) | taxon index | – | integer 0–14 | set at recruitment |
| tree slot | $s$ (`slow`) | consecutive slow-growth years | yr | integer ≥ 0 | yes |
| tree slot | $d_0$ | diameter beyond the allometric one: a planted stem's measured excess, or the excess from a `dbh_growth` option | cm | float; absent unless used | yes |
| height bin (bins) | $N_{k,\tau}$ | stems of taxon $\tau$ in bin $k$ | stems | float ≥ 0, whole numbers by default | yes |
| height bin | $S_{k,\tau,a}$ | share of those stems with $a$ = 0, 1, 2, 3+ slow years | – | 0–1, sums to 1 | yes |
| stand | $f$ (`frac`) | class fraction of the cell | – | 0–1 | when the ground changes it |
| stand | $M$ (`soil`) | soil maturity | yr | ≥ 0 | yes when tracked |

Height is the tree's state; diameter, crown area and basal area are derived from it (section 7.6). Bin heights are
fixed: $h_k = H_0 + k\,\Delta h$ with $\Delta h = (h_{top} - H_0)/(K - 0.5)$, $h_{top}$ = 46 m, $K$ = 40.

**Scales.**
- **Time:** one step is one year. Runs are typically 50 years (pinewoods), 400–800 years (benchmarks to equilibrium)
  or longer.
- **Space:** two-dimensional, discrete square cells; no position within a stand.
  - Cell side is set by the ground: 30 m on the designed grounds, 14.14 m (200 m²) for the pinewoods plots, and the
    store's resolution for tiles from wold.
  - Edges are closed by default, or wrapped (toroidal).
  - Extent runs from one stand to tiled grids; the largest run so far is a 10 km square. A tiled run equals the
    untiled run exactly (section 8.1). National extent is a design aim, not yet run.
- **Within a stand:** light is resolved in 48 horizontal layers of 1 m.

## 3. Process overview and scheduling

**What a year does.** Each stand, independently except for seed dispersal, runs the steps below in this order
(`Model.step`, `weald/core/model.py`). All stands run each step together, as array operations, so no stand goes first.
Every rate in step 2 is computed from the state at the start of the year.

1. **Class change.** If the ground's class fractions differ from last year's:
   - bins move stems from shrinking to growing classes of the same cell, keeping densities;
   - individuals take the new fractions without moving trees (GAP 1).
   Trees on treeless classes, or on classes with no area left, are removed.
2. **Rates, deaths and growth** (`phase_a`):
   1. Light: each tree's leaf area is put in the layer at its height, and light is computed down the layers.
   2. Drivers: temperature, drought, waterlogging, flooding, base status and cold give factors between 0 and 1.
   3. Growth rate and growth reduction $R$, from light at the tree's layer and the drivers.
   4. Seed production, by mature trees, from crown area.
   5. Slow-growth years: each tree's count goes up by one if this year's growth is slow, and back to 0 if not.
   6. Mortality: each tree's hazards are summed and a death is drawn.
   7. Stand-replacing disturbance: a patch reset at a fixed return interval and, where the ground supplies it, scour.
      Either kills every tree in the stand.
   8. Growth of the survivors: individuals by an Euler step in height; bins by moving stems up between bins.
3. **Seed arrival:** seed from all stands in a cell is pooled per m² of cell, or spread by a dispersal kernel over
   cells. Seed rain, a constant per m², is added.
4. **Establishment and soil** (`phase_b`): recruits per m² from seed, floor light, climate gates and a shared cap.
   They enter at $H_0$ = 1.3 m. Soil maturity advances.
5. **Observation:** stems, basal area, height sum and maximum, crown area, recruits and deaths, per stand and taxon,
   summed to rows or the domain if asked.

**Why this order.** It is ForClim's (Bugmann 1996) in outline: environment, then growth and death from the same
year's conditions, then establishment under the canopy as it stood. Seed production and establishment light are both
read before the year's deaths, so a tree that dies this year still seeds and shades this year's recruits. Deaths come
before growth, so a tree that dies does not grow first.

**The run loop.** `Runner.run` steps years in chunks (default 10):
1. It asks the ground for a chunk's forcing.
2. It runs the chunk as one compiled scan.
3. It hands the ground the last year's crown cover through `accept()`.
A ground that needs yearly exchange declares it (`yearly`), and the runner then refuses any chunk but 1 (section 7.16). Stands that cannot hold trees (treeless, or
with no area) are not stepped (`compact`). This changes no result: draws are keyed by original cell and class, and the
compact step gives the dense step's results bit for bit.

## 4. Design concepts

**Basic principles.** weald is a gap model in the JABOWA–ForClim line:
- trees compete for light in a vertically layered stand;
- each grows at an optimum rate reduced by light, temperature and drought;
- each dies at a background rate plus a stress rate after suppressed growth;
- recruits establish under the canopy when climate and light allow.
Two things are added to that line:
- two representations of the same processes, so that their difference can be measured;
- a declared interface to the ground, so the ground model can be swapped.

**Emergence.** These emerge from the trees' interactions:
- which taxa lead;
- basal area, stem density, the height and diameter structure;
- succession after disturbance;
- the self-thinning line;
- where each taxon sits along climate and soil gradients.

These are imposed:
- each tree's height curve in full light (logistic, section 7.5);
- the diameter–height relation (section 7.6);
- crown size by diameter.

**Adaptation, objectives, learning, prediction.** Not used: trees have no decisions.

**Sensing.** A tree responds to:
- the light at the middle of its own 1 m layer;
- its stand's climate, drought index, wetness, flood days and base status.
It senses nothing about other stands. Establishment senses the light on the stand floor.

**Interaction.** Trees interact in three ways:
- **light**, one-sided: leaf area above a tree shades it, and taller trees are not shaded by shorter ones except
  within their own layer;
- **the shared cap on recruits** per m² of stand;
- **seed**, pooled within a cell or spread between cells by a kernel.
There is no below-ground competition between trees. Soil water does not depend on the trees in the default
configuration (section 7.2).

**Stochasticity.** Every random draw is keyed by (seed, year, global cell, process, element) through a counter-based
hash (`weald/core/rng.py`). The same stand gets the same draws however the domain is tiled, batched or restarted.
Draws are used for:
- deaths (a uniform per tree; whole stems per bin);
- stand-replacing events;
- recruits (stochastic rounding by default, Poisson under `draws: binomial`);
- placement of recruits into free slots;
- bins' upward moves of whole stems;
- clearing and planting edits.

**Collectives.** None. Stands are spatial units, not agents.

**Observation.** The model writes one standard table (`weald/observe/table.py`): per stand (or row, or domain), taxon
and year, it gives stems, basal area, mean and maximum height, crown cover, recruits and deaths. The benchmark harness
scores that table, never the model object, so any model that writes it can be scored. Basal area counts every live stem
from 1.3 m. The pinewoods comparison counts stems of at least 5 cm diameter, from the final state (section 8.2).

## 5. Initialisation

**Default: bare ground.**
- Every slot is empty and every bin holds zero stems.
- Class fractions come from the ground's first forcing year.
- Tracked soil maturity starts at 0 (`soil_start`); supplied soil maturity is read from the ground.
- Forest then arises from seed. Benchmark runs use ForClim's assumption that seed of every taxon is always available
  (`seed_rain` = ∞, section 7.10), or a finite rain.

**Planting.** `Runner.plant(state, taxon, stems, height, dbh=None)` puts whole stems of one taxon at one height into
free slots, or into the bin containing that height.
- With `dbh`, an individual keeps a measured diameter. The excess over the allometric diameter at that height is held
  in $d_0$, and $d_0$ is never negative.
- Without `dbh`, a stem past the allometric cap starts at the cap's diameter (section 7.6).
- `Runner.clear` removes a share of stems by taxon and, optionally, height range.
Both return the stems moved, so the stem ledger stays exact.

**Pinewoods start** (`tools/pinewoods/practice.py`). Each 1971 plot of 200 m² is one stand of individuals. Its live
native stems of at least 5 cm are planted at heights from the inverted diameter–height curve. By default, stems under 5 cm are
taken from nests 1 and 3 only, each counted twice (`--small q13`). Stems past the diameter cap start at the cap, or keep
their measured diameter with `--start-dbh keep`.

**Saved states.** `Runner.load` restores a checkpoint. It refuses a bins state saved under another bin layout.

## 6. Input data

weald reads ground only through the `Ground` interface (`weald/ground/contract.py`): `static()`, `forcing(years)` and
`accept(year, fields)`. The fields, their units and whether they are static, slow or yearly are registered in
`FIELDS`.

| Field | Unit | Shape after the grid | Used by |
|---|---|---|---|
| `site_fraction` | 0–1 | class | stands' areas |
| `soil_depth`, `base_status` | m, 0–1 | class (or cell) | drought index; establishment filter |
| `flood_days`, `scour`, `wetness` | d/yr, 1/yr, 0–1 | class | flood stress; stand-replacing scour; waterlogging |
| `tas`, `pr`, `pet` | °C, mm, mm | month | drought index; degree days |
| `t_cold`, `t_warm` | °C | – | cold and warmth limits |
| `gdd5`, `gdd55` | °C·d | – | degree days above 5 and 5.5 °C |
| `aet_pet_tm` | 0–1 | class | the ForClim drought index, when the ground computes it |
| `swc_top`, `swc_sub` | mm | class, month | two-layer drought indices only |
| `moisture` | 0–1 | – | the older `degree_day_drought` driver only |
| `soil_maturity` | yr | – | establishment, when soil is supplied |
| `tx_flower` | °C | – | lime's seed set under `seed_warmth: pigott` |
| `est_scale` | – | class, taxon | optional multiplier on establishment (browsing hook) |

**Ownership.** For soil maturity and soil water, a run declares whether weald tracks the variable or the ground
supplies it (`ground: {soil, water}`). A missing supplied field is an error at start (`check_ground`).

**Grounds used so far:**
- **SyntheticGround** (`weald/ground/synthetic.py`). A designed climate per cell:
  - monthly temperature as a cosine around a mean, with optional yearly noise keyed by (seed, year);
  - rain spread evenly over the months;
  - Thornthwaite PET at 52° N by default.
  It supplies the ForClim index from its own bucket, with the previous year as spin-up, and designed landforms (flat,
  ramp, catena, valley, island).
- **TileGround** (`weald/ground/tiles.py`). A box from a wold tile store: one average year, repeated (section 7.16, A).
- **WoldGround**, in wold's repository. Live coupling year by year (section 7.16, B).
- **PlotGround** (`tools/pinewoods/practice.py`). A SyntheticGround whose monthly temperature, rain and PET come from
  wold's yearly series for each pinewood, 1971–2020. Soil depth and base status are share-weighted from the wood's soil
  map units. The water store is 150 mm per m.

**Climate under `climate: yearly`.** When the ground gives each year's weather, the cold limits read a 20-year running
mean of the coldest month, as LPJ-GUESS defines `tcmin_est` and `tcmin_surv`. The runner keeps that mean. The other
limits read the year.

**Data under their own licences.** `checks/data/README.md` lists every file of others' data here, with its licence and
credit. The scores of checks 2.1 to 2.6 and the death rates counted in reserves contain information from *Calibration
data for empirical mortality models of 18 European tree species* (Hülsmann et al. 2017,
https://doi.org/10.16904/envidat.27), which is made available here under the Open Database License (ODbL) v1.0,
https://opendatacommons.org/licenses/odbl/1-0/.

## 7. Submodels

Defaults are those of the `forclim-like` recipe (`weald/recipes/forclim-like.yaml`) and `Config`
(`weald/core/model.py`). Every rule, constant and trait used by that recipe, with its status (published, adapted,
fitted, assumed, borrowed, measured) and citation, is in the generated tables `paper/tables/forclim-like/` (rules.csv,
constants.csv, traits.csv, provenance.md). 
Of the constants the default recipe reads, 24 of 50 are assumed; of its trait values, 226 of 630
(`paper/tables/forclim-like/count.csv`).

Symbols used throughout:
- $h$: height, m;
- $d$: diameter at breast height (dbh), cm;
- $h_{max}$: a taxon's maximum height, m;
- $H_0$ = 1.3 m: recruit height;
- $R$: the growth reduction factor, 0–1;
- $L$: relative light, 0–1.
Per-taxon traits are in the library `weald/taxa/data/british15.yaml`, each with value, unit, source and method.

### 7.1 Temperature: degree days, cold and warmth

**What and why.** The growing season's warmth slows growth where it is short. Cold winters bar establishment and kill
trees below a survival limit.

**Equations** (`rates.degree_day_drought`):

$$f_{gdd} = \mathrm{clip}\!\left(1 - e^{(G_{min} - G)\,k_G},\ 0,\ 1\right)$$

- $G$, under the default `gdd_scale: forclim1994`: ForClim 1994's degree days, computed by weald from the monthly means
  (Bugmann 1994 eq. 3.72):
  $$G = \sum_{m=1}^{12} \Big(30.5\,\max(T_m - 5.5,\ 0) + c(T_m)\Big)$$
  $c(T)$ is Bugmann's Tab. 3.9 correction, interpolated: the days above 5.5 °C that a month's spread around its mean
  adds. It is largest near the threshold (62.6 °C·d at 5.24 °C). On a cool Lake District cell it adds about 340 °C·d.
- $G_{min}$: the taxon's `kddmin94`, Bugmann 1994 Tab. 3.10. ForClim's limits were recalculated with this sum, and
  ForClim still uses them (GMD 17:2727, 2024).
- Other settings:
  - `forclim1994_sum`: Huber 2019 ch. 4's expert-revised `kddmin` on the same sum;
  - `forclim`: `kddmin` on the plain monthly sum above 5.5 °C (`gdd55`; the rule up to weald-candidate-2);
  - `lpjguess`: `gdd5min_est` above 5 °C.
- $k_G$ = 0.0013.
- Taxa that Bugmann 1994 lacks (goat willow, juniper, holly, cherry, crab apple) keep `kddmin` as `kddmin94`, marked
  assumed.

Establishment is allowed only if all of these hold:
- $T_c \ge$ `tcmin_est`, where $T_c$ is the coldest month;
- $T_w \ge$ `twmin_est`, where $T_w$ is the warmest month;
- $G \ge G_{min}$;
- the drought index $m \ge \alpha_{min}$ (section 7.2).

A cold hazard of 1.0 a year applies when $T_c <$ `tcmin_surv`. Under `climate: yearly`, $T_c$ is the 20-year running mean
of the coldest month; otherwise it is the ground's average year.

**Source and changes.**
- The degree-day form is ForClim's, with TreeMig's constant.
  - TreeMig sets $k_G$ per species as $1.385/\Delta_{75}$ (TreeMig documentation 2025, eq. 44).
  - weald uses one value for all taxa (assumed).
- The cold and warmth gates are LPJ-GUESS's bioclimatic limits (`europe.ins`).
  - LPJ-GUESS removes a plant type outright below `tcmin_surv`.
  - weald needs a rate and sets 1.0 a year, which is assumed: landsim used 0.1, uncited.

**Leaves out:** frost damage within a year, and late frost.

### 7.2 Drought

**What and why.** Dry summers slow growth, and very dry ones stop establishment.

**Equations.** With drought index $m$ (0 = no water, 1 = demand met) and the taxon's threshold
$\alpha_{min} = 1 - k_{DrTol}$ (`drought_scale: forclim`):

$$f_{dr} = \sqrt{\mathrm{clip}\!\left(1 - \frac{1 - m}{1 - \alpha_{min}},\ 0,\ 1\right)}$$

$m$ is computed by one of three indices (`drought_index`). The default is `forclim`, ForClim's one-layer monthly bucket
(`water.forclim_bucket`; Huber 2019 ch. 2 eqs. 1–9; Bugmann 1996 p. 2061). `Config`, `SyntheticGround` and `TileGround`
default to the stabilized draw rule (`forclim_draw="stabilize"`), while direct calls to `water.forclim_bucket` without
options keep the original fractional draw (`"forclim"`).

The bucket:
- **Size:** $W_{max}$ = 150 mm per m of soil depth, with no depth limit (`AWC_PER_M`, GAP 2).
- **Each month:**
  - interception: 30% of rain;
  - snow: the share of rain falling as snow goes linearly from all of it at −1 °C to none at 3 °C;
  - melt: 0.5 mm per degree-day above −1 °C, below 5.5 °C, at most the pack;
  - demand $D = \max(\mathrm{PET} - \text{intercepted}, 0)$;
  - available water $A = \max(W + P - P_i - P_{snow} + M, 0)$ mm, with opening store $W$,
    precipitation $P$, interception $P_i$, snowfall after interception $P_{snow}$, melt $M$,
    and liquid inflow $I = \max(A - W, 0)$ mm;
  - draw limit (`forclim_draw="stabilize"`): on shallow soil with $W_{max} < 120$ mm (depth under 0.8 m),
    $\text{draw} = \min\!\big(120,\ W + I(1 - W_{max}/120)\big)$ mm, stopping at the steady store $I\,W_{max}/120$
    instead of overshooting it; on deeper soil ($W_{max} \ge 120$ mm), ForClim's fractional draw
    $\text{draw} = 120\,W/W_{max}$ mm;
  - evaporation $E = \min(\text{draw}, D, A)$ mm and closing store $\min(A-E, W_{max})$.
    Any excess drains away.
- **The index:** $m = \sum E / \sum D$ over months at or above 5.5 °C, or 1 if there are none.
- **Spin-up:** the bucket starts full in the previous year.

**Known fault.** Stabilizing shallow draw removes the alternate-month oscillation below 0.8 m (at 240 mm/year of even
rain at 52° N, 10 °C mean, 7 °C amplitude, Thornthwaite PET, AET/PET is 0.248 at both 0.4 m and 0.8 m; under the older
`forclim_draw="forclim"` it fell from 0.267 at 0.4 m to 0.248 at 0.8 m). Deeper soil can still read slightly drier in
colder, drier climates even on unchanged deep soils: at 5 °C mean, 10 °C amplitude and 190 mm/year, AET/PET falls from
0.2386 at 0.80 m to 0.2385 at 0.81 m.

The ground may supply $m$ as `aet_pet_tm`. SyntheticGround and TileGround compute it with this bucket and a previous
year. In wold's engine (coupling B) wold computes it with its own copy. With water tracked by weald, the runner asks
the ground for the configured `forclim_draw` (as `tracked_aet_pet_tm`), so SyntheticGround and TileGround keep their
previous-year spin-up, including through Patched and PartedGround.
If the ground supplies only `aet_pet_tm`, as LandsimGround does, tracked water keeps that index under
`forclim_draw="forclim"`. It raises an error for `"stabilize"` or `"full_access"` because the ground cannot
confirm which draw it used. Only when neither index is available does weald start the year with a full bucket
and use that year's weather alone (GAP 3).

Alternatives, not defaults:
- **`forclim_draw="forclim"` and `forclim_draw="full_access"`.** `"forclim"` uses ForClim's original fractional draw
  $120\,W/W_{max}$ at all depths (retaining the shallow-soil oscillation below 0.8 m). `"full_access"` drops the
  fractional draw at all depths ($E = \min(120, D, A)$), preserving depth order everywhere while altering deep soils.
- **`supply_pet` and `annual_supply`.** These read weald's two-layer bucket:
  - a 0.3 m top layer and a subsoil, each at 150 mm/m;
  - at most 80% of the top store and 40% of the subsoil drawn a month;
  - a taxon's roots reach the share of the subsoil above its `root_depth`.
- **`est_gate: top_fraction`.** The establishment gate reads the top layer's fill (LPJ-GUESS's `awcont`).

**Source and changes.**
- The square-root response is ForClim's (Bassett 1964, via Bugmann 1996).
- $k_{DrTol}$ per taxon is from ForClim's parameter tables, as listed in the trait library.
- Using $\alpha_{min}$ as an establishment gate is LPJ-GUESS's idea, here on ForClim's index.

**Leaves out:**
- trees drawing down the soil water (the bucket does not see the canopy, except in tracked water with the two-layer
  bucket, where demand is $0.4 + 0.6(1 - e^{-\tau})$);
- groundwater, except through wold's water table in coupling B;
- drought-induced mortality as such: drought kills only through slow growth (section 7.7).

### 7.3 Waterlogging, flooding and base status

**What and why.**
- Wet ground slows trees that cannot tolerate it.
- Flooding kills trees that cannot tolerate it.
- A mismatch between a taxon's preferred soil reaction and the site's base status cuts establishment.

**Equations** (`rates.degree_day_soil_water`):

$$f_{wet} = \mathrm{clip}\big(1 - w\,(1 - \omega),\ 0,\ 1\big)$$

- $w$: the stand's wetness, 0 free-draining to 1 saturated.
- $\omega$: the taxon's waterlogging tolerance `wl_tol`, 0–1.

The following flood equation applies to the older `wet_rule="weald"`. The default replaces it in section 7.17.

$$s_{fl} = \mathrm{clip}\!\left(\frac{F}{60},\ 0,\ 1\right)(1 - \omega),\qquad \text{flood hazard} = 0.3\, s_{fl},\qquad f_{flood} = 1 - s_{fl}$$

- $F$: flood days a year.
- $f_{flood}$ multiplies establishment.

$$f_{base} = 1 - 0.5\left(1 - e^{-\frac12\left(\frac{r_{site} - r_\tau}{2}\right)^2}\right),\qquad r_{site} = 2 + 6\,b$$

- $b$: base status, 0–1.
- $r_\tau$: the taxon's Ellenberg R value.
- $f_{base}$ multiplies establishment.

**Source and changes.**
- $f_{wet}$ uses Niinemets & Valladares (2006) tolerances, via the trait library. The linear form is weald's (assumed).
- The flood rule is assumed. No flood-duration mortality rule was found for these taxa (`FLOOD_FULL` 60 d and
  `FLOOD_HAZARD` 0.3 are priors).
- The base-status filter is landsim's prior (weight 0.5, sd 2 Ellenberg units).

The old rule can be tested with a 20-day threshold by passing
$60\,\mathrm{clip}((F - 20)/40, 0, 1)$ as $F$. GAP 4.

**Leaves out:** flood timing (a summer flood is worse than a winter one), and anoxia as a soil state.

### 7.4 Light

**What and why.** Taller trees shade shorter ones. Light is the main axis of competition.

**Equations** (`rates.layered_beer_lambert`, `Model._tau`, `canopy: forclim1994`).
- Each live tree's foliage is ForClim's mean foliage curve, $F = k_{C2}\, k_{A1}\, d^{k_{A2}}$ m² of double-sided
  leaf area (Bugmann 1994 eqs. 3.18–3.21; $k_{C1}$ cancels). $k_{A1}$ and $k_{A2}$ are from Bugmann 1994 Tab. A-3,
  $k_{C2}$ from Huber 2019 ch. 1 Table 1.
- $F \cdot k_{LAtt}$, with $k_{LAtt}$ = 0.25 (Huber 2019 ch. 1 Table 1), is put in the 1 m layer containing the tree's
  height and divided by the stand's area. This gives the optical depth $\tau_l$ of layer $l$.
- Light at the middle of layer $l$ is
  $$L_l = \exp\!\Big(-\sum_{j > l} \tau_j - \tfrac12 \tau_l\Big),$$
  and light on the floor is $\exp(-\sum_l \tau_l)$.
- A tree's light response is ForClim's (`light_curve: forclim1994`, Bugmann 1994 eqs. 3.22–3.24): the shade-tolerant
  curve $g_1 = 1 - e^{-4.64 (L - 0.05)}$ and the intolerant one $g_9 = 2.24\,(1 - e^{-1.136 (L - 0.08)})$, mixed by the
  light class $k_{La}$ = 1–9:
  $$f_L = \max\!\Big(g_1 + \frac{k_{La} - 1}{8}(g_9 - g_1),\ 0\Big).$$
- Diameter classes put each class's foliage in the layer of its mean height.

**Source and changes.**
- The layering, Beer–Lambert law, foliage curve and light response are ForClim's (Huber 2019 ch. 3 p. 145; Bugmann
  1994).
- ForClim fixes a tree's foliage in the patch; weald stacks it in 1 m layers by height.

**Preset `weald-height`** (the rule before this one): leaf area $A_c \cdot \mathrm{LAI}_{crown} \cdot k_\tau$, with crown
area $A_c$ (section 7.6), $\mathrm{LAI}_{crown}$ = 3 and $k_\tau = -\ln(\mathrm{cast}_\tau)/5$ from a `cast` prior; light
response $(1 - e^{-4.64 (L - l_c)})/(1 - e^{-4.64 (1 - l_c)})$ clipped to [0, 1], with the taxon's compensation point
$l_c$ (TreeMig documentation 2025, eq. 43, after Botkin 1972). Its leaf area per tree is too small for pure stands to
shade themselves: pure pine, beech and oak reach 101, 120 and 77 m²/ha with 7–49% light on the floor.

**Leaves out:**
- crown depth: a crown's leaf area sits in one layer;
- horizontal position, and the sun's angle;
- light from neighbouring stands.

### 7.5 Growth

**What and why.** Diameter is weald's state, as in ForClim. A tree in full light follows ForClim's diameter increment,
limits reduce it, and height follows diameter.

**Equations** (`rates.dbh_increment`, `rates.f_h`, `growth_state: diameter`):

$$\frac{dD}{dt} = k_G\, D\, \frac{1 - H/h_{max}}{2H + f_h D}\, R,\qquad \frac{dH}{dt} = f_h \frac{dD}{dt},\qquad
f_h = g_S\Big(1 - \frac{H - H_0}{h_{max} - H_0}\Big),$$

$$R = \big(f_L\, f_{gdd}\, f_{dr}\, f_{wet}\big)^{1/2},$$

with $D$ in cm and $H$ in cm inside the fraction (Bugmann 1996 eq. 1 p. 2057; Huber 2019 ch. 3 App. S1 eqs. 1–5
p. 184).
- Recruits enter at $D$ = 1.27 cm and $H_0$ = 1.3 m.
- $g_S = k_{SMin} + k_{E1}(1 - L)$ (`allometry: light`). Trees in shade grow taller for their diameter.
  $k_{SMin} = (1.3\,k_{La} + 39.5)/100$ and $k_{E1} = (14\,k_{La} + 13)/100$ m/cm, from the light class (App. S1
  eqs. 4–5).
- $k_G$ is set so the optimum peak increment is 2 cm/yr for $h_{max} \ge$ 30 m and 1 cm/yr below (`kg_rule: g1`,
  Huber 2019 ch. 3 p. 136).

**Integration.**
- Individuals: one forward Euler step a year. Light and drivers are held for the year. Against the same equations
  solved at 1/1000 yr, the yearly step is 1.3% off at 300 years (section 8.1).
- Bins: stems cross diameter classes by an upwind scheme. The share leaving a class is traced back from its upper
  face, with growth interpolated linearly between class centres (`bin_flux: face`), so classes converge at first order
  (1.02) to the same solution. Each class carries its stems' mean height, which grows by $f_h$ times the rate stems
  cross the class, and movers carry their height into the next class. The top class does not move.
- Whole stems move by stochastic rounding.

**Combination rule (`combine`).** The default is the square root (Huber 2019 R1). Options are the cube root (ForClim,
Bugmann 1996 eq. 2), multiplicative (JABOWA), minimum (Liebig), and a geometric form with light outside the root.

**Preset `weald-height`.** Height is the state and grows logistically,
$$\frac{dh}{dt} = r\,h\,\Big(1 - \frac{h}{h_{max}}\Big) R,\qquad r = \frac{1}{\mathrm{canopy\_yr}} \ln\frac{h_{max}/H_0 - 1}{h_{max}/h_t - 1},\quad h_t = \min(15,\ 0.8\,h_{max}),$$
so a tree in full light reaches $h_t$ from $H_0$ in `canopy_yr` years. Diameter follows from height (section 7.6).
Bins are fixed height classes, and stems leave a class at the centre's rate (`bin_flux: centre`).

**Source and changes.**
- The increment, height–diameter rule and reduction-factor form are ForClim's.
- $f_{base}$ and $f_{flood}$ do not enter growth; they act on establishment, and flooding on mortality.

**Leaves out:** carbon balance, respiration, nutrient limitation (ForClim's nitrogen factor, held at 100 kg/ha in
Bugmann 1994, is absent), CO₂, and within-year timing.

### 7.6 Diameter, crown and basal area (allometry)

**What and why.** Crown area seeds; basal area is the main output. Both come from diameter. Under the default, diameter
is the state (section 7.5) and $d = D$; the rest of this section is the preset `weald-height`, where diameter comes from
height.

**Equations** (`rates.dbh`, `crown_area`, `basal_area`):

$$x = \mathrm{clip}\!\left(\frac{h - H_0}{h_{max} - H_0},\ 0,\ X_{max}\right),\qquad d = -\frac{h_{max} - H_0}{S}\ln(1 - x) + 0.5\,[h > 0] + d_0$$

$$A_c = c_\tau\, d^{1.5},\qquad \mathrm{BA} = \pi \left(\frac{d}{200}\right)^2 \ \mathrm{m^2}$$

- $S$ = 1.2 m/cm: the initial slope of height on diameter.
- $X_{max}$ = 0.9.
- $c_\tau$ = `a_adult` / $d_{ref}^{1.5}$, where $d_{ref}$ is the diameter at 0.9 $h_{max}$.
- $d_0$ is zero unless a stem was planted at a measured diameter or a `dbh_growth` option is on (sections 5 and below).

**The cap.**
- The inverse of the height curve diverges as $h \to h_{max}$, so the share $x$ is clipped at 0.9. Past that height a
  tree's diameter stops: at 55.6 cm for pine and 46.0 cm for birch (h_max 30 and 25 m).
- Writing $\dot d$ for the implied diameter increment,
  $$\dot d = R\, r\, h\, \frac{h_{max} - H_0}{S\, h_{max}},$$
  which rises with height to its largest value at the cap, then drops to zero. For pine at $R$ = 1 the equation gives 0.59 cm/yr
  at 10 cm, 1.19 at 30 cm and 1.49 at the cap.
- At equilibrium, 76% (mesic probe) and 81% (a dry British site) of basal area sits in trees at the cap
  (`tools/probe_cap.py`, section 8.2).
- So the cap, not a balance of growth and death, bounds closed-forest basal area. GAP 5.

**Options, not defaults** (`dbh_growth`, individuals under `weald-height` only):
- `past_cap`: past the cap, diameter keeps growing at the cap rate times $R$.
- `fish2010`, `adams2009`: pine's increment is set by size from Fish et al. 2010 (Fig. 5, read by eye) or Adams et al.
  2009 (eq. 3, no competition).
These are diagnostics. Each changes $d_0$ by the difference from the allometric increment.

**Source and changes.**
- The height–diameter form integrates ForClim's $dH = f_h\, dD$ with $f_h = g_S(1 - (H - 1.3)/(h_{max} - 1.3))$
  (Huber 2019 ch. 3 App. S1 eqs. 1–3, p. 185), taking a constant $g_S = S$. ForClim's $g_S$ depends on species and
  light, about 0.4–1.9 m/cm.
- The crown exponent 1.5 lies within Wehrli et al. 2007 (foliage ∝ $d^{1.4-1.7}$) and LPJ-GUESS (1.6).

**Unexplained:**
- the 0.5 cm added to every live tree's diameter. With it a recruit at $H_0$ has $d$ = 0.5 cm, against ForClim's 1.27 cm
  (GAP 6);
- the use of 0.9 $h_{max}$, rather than the cap height, for $d_{ref}$.

**Leaves out:** form, taper, and crowns shaped by neighbours.

### 7.7 Mortality

**What and why.** Every tree has a background chance of dying that sets its lifespan. Trees that grow too slowly for
several years die faster. Cold and flooding add hazards.

**Equations.** Hazards add, and the chance of dying in a year is $p = 1 - e^{-\sum \lambda}$.

| Hazard (default set) | $\lambda$, per year | Source | Status |
|---|---|---|---|
| background | $\ln 100 / \mathrm{max\_age}$ (1% reach `max_age`) | Huber 2019 ch. 3 App. S1 eq. 8 p. 187 | published |
| slow growth (`slow_growth_forclim`) | $-\ln(1 - p)$ once growth has been slow for 3 consecutive years: $p$ = 0.049 from 4 cm dbh, 0.30 below (section 7.17); ForClim's 0.368 by `stress_p=None` | Marano 2026; Hülsmann 2018 data; Dekker 2009; ForClim: Huber 2019 ch. 3 p. 141, Bugmann 1996 eq. 3 | adapted |
| cold | 1.0 when $T_c <$ `tcmin_surv` | LPJ-GUESS threshold | assumed |
| flood | limits (section 7.17), formerly $0.3\, s_{fl}$ (section 7.3) | none | ramp assumed |

**When growth counts as slow.** A year's growth is slow if either:
- the diameter increment is below 0.03 cm, or
- $R < 0.1$.
Under `weald-height`, trees past the diameter cap are judged on $R$ alone (`stress_capped: exempt`), because their
increment is always zero.

**Draws.**
- Individuals die by a keyed uniform draw.
- Bins hold each bin's stems split by 0, 1, 2 and 3+ slow years; whole deaths are drawn by stochastic rounding with
  each class's hazard.

**Source and changes.**
- ForClim's thresholds are used. Bugmann 1996 p. 2059 gives at least two slow years; Huber's three are used.
- ForClim's 0.368 (`kSlowGrP`) is a yearly probability: Bugmann scales stress mortality so that 1% of trees survive
  10 years, $(1 - 0.368)^{10} = 0.010$, and adds it to background mortality as a probability (eq. 3). weald converts it
  to the hazard 0.459, so that a stressed tree with no other hazard dies with probability 0.368. `stress_as: hazard`
  uses 0.368 itself as the hazard (a yearly chance of 0.308).
- `slow_growth_stress`, a ramp on $R$ with no memory, is kept as an option.

**Leaves out:**
- mortality rising with size or age beyond the background rate;
- drought kill other than through slow growth;
- pests, and disease but for the two below.
Storms and browsing are in section 7.17.

**Elm disease and ash dieback** (`disease`, off by default; `low` or `high` for runs from today on). Both are present
everywhere from the first year, at steady rates; there is no spread and there are no waves.
- Elms of 10 cm or more die at 0.7 % (low) or 29 % (high) a year, as marked trees did in Scotland and in one plot in
  north-west England between 1977 and 1980 (Greig and Gibbs 1983). Smaller elms are spared. The 10 cm is assumed.
- Ash dies at a yearly rate by trunk, under 5 cm, 5 to 25, and over 25: 35, 10.5 and 3.2 % (high, Marçais et al. 2017),
  or 5.3, 1.6 and 0.6 % (low, from Klesse et al. 2021; the first a guess). 5 % (high) or 40 % (low) of ash are never
  killed. Each tree draws this once and keeps it, but does not pass it on to its seedlings.
- `ash_inherit`, off by default, passes it on: (heritability, starting share, share of pollen from outside, share of seed
  from outside). A hidden score is $A + E$, with variances $h^2$ and $1 - h^2$, and a tree is spared if it is over the
  line that spares the starting share. A seedling's $A$ is half of each parent's plus a draw of variance $h^2/2$.
  Mothers count by the seed that lands, fathers by ripe crown over the whole wood; ash outside is unselected. Trials
  give 0.4 to 0.5 for crown damage; for death that holds only if death has no inherited part of its own. Seedlings under
  1.3 m do not die of dieback here, so the rise is too slow; nothing makes tolerance costly, so it may also run too far.
- The rules for ash need single trees, since they follow each tree's draw.

### 7.8 Stand-replacing disturbance

**What and why.** Gaps open when a stand is cleared. ForClim's shifting-mosaic runs use this to represent all
stand-replacing events.

**Equation.** Each stand is cleared with probability $p = 1 - (1 - 1/I)(1 - \sigma)$ a year, killing every tree.
- $I$ = 300 yr: the return interval (`disturbance_interval`).
- $\sigma$: the class's scour rate, when the ground supplies one.

**Source.** Huber 2019 ch. 3 p. 141 (`kDistP` kills all trees on a patch) and p. 145 (300-year period, after
Schumacher 2004 and Janda et al. 2017). Scour is weald's, with wold's class values.

**Leaves out:** partial disturbance, size-selective windthrow, and spatial spread of a disturbance between cells. The
pinewoods plots are 200 m², so one reset clears a whole plot (GAP 7).

### 7.9 Seed production

**What and why.** Mature trees produce seed in proportion to crown area, where the summer is warm enough for seed to
ripen.

**Equation** (`rates.per_crown_area`): seeds per tree per year
$= q_\tau \cdot A_c \cdot [h \ge h_{mat}] \cdot \text{seed\_ok}$.
- $q_\tau$: the taxon's `seed_m2`.
- $h_{mat}$: the height on the full-light curve at `maturity_yr`, at most 0.9 $h_{max}$.
- seed\_ok: the warmest month is at least `tw_seed`. Under `seed_warmth: pigott`, lime's fertilised share comes instead
  from the July–August mean daily maximum (Pigott & Huntley 1981; `tools/lime_fertility.py`).

**Source.** Per-m² scaling is landsim's assumption. TreeMig gives seed per tree, depending on height and species
(Lischke et al. 2006 p. 411).

**Leaves out:** mast years, seed predation, and age-related decline.

### 7.10 Seed arrival and dispersal

**What and why.** Seed lands where it is shed, or is spread between cells.

**Equations.**
- **Default (`dispersal: none`).** Seed from all stands of a cell is pooled per m² of the cell's area, and every stand
  of the cell receives that density.
- **Kernels** (`two_dt`, `exponential`, `gaussian`). Seed leaving a cell is spread by a radial kernel integrated against
  the cell-overlap tent (landsim, after TreeMig), truncated at `support_m` = 150 m and renormalised.
  - The 2Dt kernel is $f(r) = 1/(\pi u^2 (1 + r^2/u^2)^2)$ (Clark et al. 1999 eq. 8, $p$ = 1), with $u$ the
    taxon's `disp_m`.
  - Edges are closed or wrapped.
- **Seed rain.** A constant density per m² for every taxon is added: `seed_rain`, default 0. The benchmarks use ∞,
  ForClim's "seeds of all species are always available" (Huber 2019 ch. 3 p. 131, p. 177).

**Leaves out:** long-distance dispersal beyond the support, animal dispersal, and seed banks.

### 7.11 Establishment

**What and why.** Recruits appear at 1.3 m where seed, light and climate allow. Each taxon enters on its own, as in
ForClim, and only where seed lands.

**Equation** (`establishment: forclim1994_seeded`; `rates.forclim94_recruits`). Per taxon and year:

$$\text{recruits per m}^2 = \frac{k_{EstP}\,(n + 1)/2}{A_{patch}}\;[L_{floor} \ge \theta(k_{Ly})]\;\text{gates}\;\Big(1 - e^{-\rho_\tau/1.0}\Big)\,[\cdot\ \text{est\_scale}]$$

- $k_{EstP}$ = 0.1, $n = \lfloor k_{EstNr} A_{patch} + 0.5\rfloor$ with $k_{EstNr}$ = 0.006 m⁻² and $A_{patch}$ = 833.3 m²
  (Bugmann 1994 eqs. 3.2–3.7, Tab. 3.12).
- $\theta(k_{Ly})$, the floor light a taxon needs: $0.025\,(k_{Ly} - 1)$ for $k_{Ly} < 5$, else $0.1\,k_{Ly} - 0.4$.
  For pine ($k_{Ly}$ 7) that is 30%.
- gates: the cold, warmth, degree-day and drought gates of section 7.1.
- $\rho_\tau$: seed per m² (sections 7.9–7.10); 1 seed/m² is weald's half-saturation, a prior.
- 0 for `est_cap` shuts entry under every rule.

Expected recruits per stand are rounded stochastically and placed in free slots. If the free slots run out, they are
shared among taxa by keyed systematic sampling in a keyed random order.

**Source and changes.**
- The rate, the light gate and the absence of a shared cap are ForClim 1994's. ForClim assumes seed is always available
  (Huber 2019 ch. 3 p. 131). weald multiplies by its seed saturation, so where seed is plentiful the rule is
  ForClim's, and dispersal and low seed rain still limit entry.
- With seed rain of 0.02 m⁻² yr⁻¹, entry before the first local trees seed is 2% of ForClim's rate.

**Option `establishment: weald`** (the rule before; presets `candidate-1`, `weald-height`):
$s_\tau = e_\tau(1 - e^{-\rho_\tau})$ scaled so $\sum_\tau s_\tau \le$ 0.01 m⁻² yr⁻¹, times the light response
$f_L(L_{floor})$, gates, $f_{wet}$, soil maturity, $f_{flood}$ and $f_{base}$. It fills a stand much faster: pure pine
reaches 59 m²/ha by age 50 under it, against 16 under the default and 2 in whole ForClim.

**Leaves out:**
- browsing, which only has a hook (`est_scale`, section 7.15);
- sapling stages below 1.3 m;
- a seed bank;
- under the default, the soil-maturity, wetness, flood and base-status filters on entry (they act on growth and
  mortality only).

### 7.12 Soil maturity

When tracked, soil maturity advances by $0.3 + 0.7\,(1 - L_{floor})$ years each year, so faster under a closed canopy.
When supplied, it is read from the ground; all grounds so far supply 1000 years. It enters only establishment, through
`soil_yr`. It is a prior from landsim, and no source was read.

### 7.13 Class change

When the ground changes a cell's class fractions:
- **Bins** move the stems of each shrinking class into the growing classes of the same cell, in proportion to their
  gains, keeping slow-year shares. Densities hold.
- **Individuals** do not move trees; a stand's trees stay with its new area (GAP 1).
Trees on treeless classes are removed. Fractions are static in every run reported here.

### 7.14 Representations, draws and the stem ledger

- **Two representations.** Bins and individuals call the same rate functions. Bins hold stems in diameter classes, so
  a class's trees share one diameter and its mean height; individuals carry each tree's diameter and height. Use
  individuals for boxes and any run starting from a closed wood, and bins only for national runs or from bare ground:
  from a closed start, under `bin_move: mean` each class moves as one so no stem falls behind the slow-growth line and
  stands overfill (closed pine reaches 103 m²/ha at 200 years against 63–83 for individuals), while under the default
  `bin_move: share` classes split across neighbours and can thin too heavily (closed pine falls to 28–39 m²/ha),
  whereas from bare ground the two agree; individuals cost about 1.6× as much, and `Runner.run` warns when bins starts
  from a closed wood (crown cover ≥ 0.5).
- **Draws.** Whole stems are the default (`number: whole`), by keyed stochastic rounding (`draws: round`).
  `draws: binomial` draws binomially and Poisson; it is 47–107 times slower, with a wider seed spread and the same
  means (README).
- **Ledger.** Every stem is accounted for: recruits, deaths, planting, clearing and class transfer balance exactly
  (section 8.1).

### 7.15 Edits and hooks

`Runner.plant` and `Runner.clear` edit stands between runs and return what they moved. For browsing, there are three
hooks, all of which leave default runs bit-identical:
- `clear` within a height range;
- `est_scale` per class and taxon, from the ground;
- `below(height)`, which reports stems, crown cover and leaf area within reach.
No browsing model uses them yet.

### 7.16 Coupling to the ground model

weald grows trees and wold supplies the ground they grow on. weald never imports wold. The two meet in one
interface, `Ground` (`weald/ground/contract.py`), with three calls:
- `static()`: fields that do not change;
- `forcing(years)`: fields for each year in a range;
- `accept(year, fields)`: what the trees hand back.

There are two couplings. They differ in who owns soil water and whether anything flows back, so they are kept apart.

#### A. Tiles: one way, an average year

`TileGround` (`weald/ground/tiles.py`) reads a box from a wold tile store (format `wold-tiles/2`) without importing wold.

- **What wold supplies.** One average year, repeated every year:
  - per cell: elevation, land fraction, soil depth, base status, and monthly temperature, precipitation and potential evapotranspiration (Thornthwaite);
  - per cell and habitat class: site fraction, soil depth, base status and, optionally, wetness;
  - per class, a bundle from the store's manifest: flood days, scour, treeless, wetness.
- **What weald computes itself.** All soil water. From the supplied weather and depth, weald runs its own bucket at 150 mm of available water per metre of soil (`water.AWC_PER_M`). This gives the drought index $\mathrm{AET}/\mathrm{PET}$, the two-layer stores, and degree days above 5.5 °C.
- **Constants weald fixes.** Soil maturity is 1000 years and canopy loss is zero.
- **Nothing goes back.** `accept()` does nothing.

#### B. Engine: two way, year by year

`WoldGround` (wold `experiments/switches.py`) wraps wold's engine.

- **What wold owns:** the year's weather, soil water, snow and the water table.
- **Habitat rows.** Each row of the grid is one habitat of one place, so the site fraction is 1. Areas are applied afterwards.
- **Each year, in this order:**
  1. weald asks for `forcing(y)`.
  2. wold draws year $y$'s weather and steps its water for 12 months. The crown cover it uses is the one weald handed over at the end of $y-1$, zero in the first year. wold uses that cover only when its canopy switch is `on` (bare ground between crowns) or `grass` (grass between them). When it is `off`, the default, wold assumes a closed canopy.
  3. wold hands over, per habitat:
     - the drought index as `aet_pet_tm`, and the same values as `moisture`: water drawn over water wanted, in months at or above 5.5 °C;
     - wetness; the month's temperature, precipitation and PET;
     - the coldest and warmest month, and degree days above 5 and 5.5 °C;
     - the July–August mean daily maximum;
     - the fixed soil depth, base status, flood days and scour.
  4. weald does a year: light, growth rates, seed production, mortality (scour and patch reset included), growth, then establishment and soil maturity.
  5. weald hands back crown cover per stand through `accept()`: crown area over stand area, at most 1. wold reads crown cover only.
- **This order needs `chunk=1`.** weald's runner asks for forcing one chunk of years at a time and hands back once per chunk; its default chunk is 10 years. `WoldGround` runs use `chunk=1` (`switches.grow`). With a longer chunk, wold would draw the water for the whole chunk before weald grows any of it, using one cover for all of it.
- **What weald reads and ignores in B.** wold sends the soil-water stores `swc_top` and `swc_sub` as zeros.
  - weald reads them only under the drought indices `supply_pet` or `annual_supply`, or the establishment gate `top_fraction`. None of these is a default, and none may be used in B.
  - Under the default index (`forclim`), weald reads `aet_pet_tm` and never `moisture`. `moisture` is read only by the older `degree_day_drought` driver.
  - Soil maturity is a constant 1000 years and canopy loss is zero.

#### Who owns what

| Quantity | A (tiles) | B (engine) |
|---|---|---|
| weather | wold: one average year | wold: each year |
| soil water, drought index | weald | wold |
| snow, water table | none | wold |
| flood days, scour, wetness | wold (class bundle, fixed) | wold (fixed) |
| soil depth, base status | wold (fixed) | wold (fixed) |
| trees, crown cover | weald | weald, handed to wold each year |
| river level | none | wold, fixed at the water level of bank surveys, under the riverbank only (`table=river`) |
| soil pH and bases, humus, nutrients, a changing river stage | nobody | nobody; wold's chemistry runs alone, with prescribed litter |

weald reads only a static base status. Nothing yet couples soil chemistry to the trees.

**Class values belong to the store.** Flood days, scour and wetness come from the store's manifest, so they can differ between stores.

#### The same number in two places

The bucket is coded twice, on purpose, so that weald never imports wold:
- 150 mm of water per metre of soil, a 0.3 m top layer and an open-ground demand of 0.4;
- Thornthwaite PET;
- the ForClim one-layer bucket.

On wold’s synthetic average year the two ForClim buckets agree to a relative $10^{-12}$ when both take one step per month.
With wold’s default four steps for the simple store (79defce), the largest absolute index difference is 0.0059. Nothing checks the 0.3 m layer, the 0.4 open-ground demand or the PET against each other (GAP 9).

### 7.17 Rules added since sections 7.1–7.16 were written

These are on the main branch. Where they change 7.1–7.16, they win.

**Slow-growth death (replaces 0.368 in 7.7).**
- After 3 slow years, stems from 4 cm dbh die at `stress_p` = 0.049 a year (`rates.STRESS_P_MEASURED`).
  - Marano et al. 2026 (GMD 19:1121) found ForClim's 0.368 overstates the drought deaths of dominant beech (dbh > 40 cm) 7–8×; 0.049 = 0.368 / 7.5.
  - Every taxon borrows beech's factor.
  - In Hülsmann et al. 2018's open reserve data (EnviDat doi:10.16904/envidat.27, ODbL), suppressed stems (< 0.3 mm/yr), counted from the 25 building reserves, die at 0.044 a year at 4–15 cm (0.031–0.056), 0.029 at 15–25, 0.016 at 25–40 and 0.009 over 40, so the value holds at 4–15 cm and overstates bigger stems. A third of these stems are beech.
- Stems under 4 cm (`rates.SAPLING_D`, the reserves' inventory threshold) die at `stress_p_sapling` = 0.30. This is Dekker et al. 2009 (Eur J For Res 128:455, Fig. 3) for birch and Douglas fir saplings at 0.15 mm/yr; larch 0.27, Scots pine 0.09. Every taxon borrows 0.30.
- **Old rule:** `stress_p=None` (0.368 by `stress_as`) and `stress_p_sapling=None`.

**Yew (`yew_measured`, on).** From Thomas 2010 (a synthesis of Thomas & Polwart 2003):
- seed × 0.45, the female share of British yews;
- first seed at 30 years (30–35 in the open), not 20;
- peak dbh increment 0.51 cm/yr (young rings to 2.54 mm), not the 1 cm/yr of the h_max group.

**Waterlogging (`wet_rule: limits`).**
- A month counts as saturated when its mean water depth is within `wet_depth` (0.3 m); the counted days are `WET_DAYS` a month.
- Count April through September. Use a repeated-season `sat_lim` where available (alder 183 days), otherwise the waterlogging score.
- Separately compare annual flood days with each taxon's `flood_lim`. The optional `flood_limits="fnr_checked"` (default `"library"`) replaces wych elm's misassigned 120 d limit (*U. laevis*/*U. minor* in Roeder et al. 2021) with its `wet_limit_sat` (11.0 d) and applies primary FNR class midpoints to combined birch (30.5 d), pine (23.5), aspen (37.5), crab apple (37.5) and cherry (5.0). With `wet_days="score_or_flood"`, saturation tolerance is the larger of the score-based limit and the selected flood limit (which drops alder's 183 d repeated-season limit to 180 d and bars alder at six saturated months). With `wet_days="direct_or_flood"`, repeated-season `sat_lim` is applied first (preserving alder at 183 d) before taking the maximum with the selected `flood_lim`. Switching to `fnr_checked` cuts elm saturation tolerance from 120 to about 11 days under both options, so one saturated growing-season month bars elm entry even without flooding while admitting oak and ash. Other `wet_days` settings keep their saturation thresholds.
- Exceeding either limit bars entry. Take the larger excess in days, starting at zero. Adult hazard rises linearly to 0.24 a year over 183 excess days and then stays there. The endpoint comes from seven years of ponding over alder (Boczoń 2009). The slope and its use for other species are assumptions. With the optional `wet_years` (> 1; default 1), adult wet/flood hazard fires only after `wet_years` consecutive excess years (`wet_streak >= wet_years`, resetting to zero on any non-excess year), while single-year entry bars remain active.
- With `flood_entry=True` (off by default), entry alone gets a flood limit of at least 120 days for birch, pedunculate oak, wych elm, lime, ash and rowan. Frye and Grosse (1992), Table I, found most one-year seedlings survived that long under 10 cm of water. Applying that single exposure to entry each year is an assumption. The saturation test and adult hazard still apply.
- Under `seedling_stage=True`, seedlings below 1.3 m (`state["sdl"]`) ignore flooding and saturation by default (`seedling_flood="none"`). The opt-in `seedling_flood="hazard"` applies immediate annual flood/saturation mortality $1 - e^{-h}$ ($h = \text{WET\_HAZARD} \times \text{beyond}$, without any adult `wet_years` persistence delay) to `state["sdl"]`; `seedling_flood="gate"` multiplies `state["sdl"]` each year by the annual wet/flood entry gate (respecting `flood_entry`, `flood_limits` and `wet_days`). Both options are priors.

**Storms (`disturbance` with `storm`, `storm_rule: gales`), when the ground sends a yearly gust.**
- The turning moment is ForestGALES 2.5's (Gardiner et al. 2000; Raupach 1994; secondhand through the technical appendix) for stand trees, and direct crown drag for open-grown ones.
- It is set against Nicoll et al. 2006's anchorage (Creg × stem weight), with a log-normal spread between trees (`GALES_SIGMA` 0.25, read by eye from Fig. 3).
- Shorter stems are sheltered by the neighbours' canopy (`shelter`); stems under 2 m are never felled.
- `storm_spread` is off in plain `Config`. In `boxes`, each stand shares a normal shift in log turning moment relative to anchorage. Its standard deviation is 0.15. Each tree keeps an independent 0.20, giving $0.15^2 + 0.20^2 = 0.25^2$. This split is a prior. We kept the low end of the scatter read from Fig. 3 for trees. The figure does not separate stands from trees.
- Earlier `boxes` runs (preset hash `25ba8cbe`) gave the full 0.25 to the stand, leaving only a numerical floor for trees. Equal trees then tended to fall together. The trunk-area marks picked 0.25 from 0, 0.18 and 0.25. We have yet to score 0.15 on those marks. Section 8.5 reports the earlier experiment with parts of a cell.
- `storm_edge` is unmerged and has no effect.

**Monthly ground layer (`ground_step: months`, off).** The ground layer can be stepped by month with a growth factor `much`, for coupling to grazers. Twelve months equal the yearly step to rtol 1e-12.

**Browsing (ground-supplied, absent = none).** The ground may send, by class and taxon:
- `browsed`: the share of stems within reach killed in a year;
- `browse_lost`: the share of the year's growth eaten from stems within reach, applied after slowness is judged, so held-down stems do not count as starving.

Reach is `browse_h` per class, or `Config.browse_h` (2 m, a prior) when absent. Seedlings before establishment take `est_scale`.

**Measured options, off.**
- `oak_measured`: light minimum 0.10 (Ligot et al. 2013 Table 1), acorns 65/m² (Worrell & Nixon 1991), jay caching 68.6 m (Pons & Pausas 2007).
- `crowns_measured`: adult crown areas from Pretzsch 2014 for the 12 taxa it fits itself (beech 96 m² against the library's 55).

## 8. Verification, evaluation, sensitivity and limits

Benchmark numbers are from `uv run weald bench --full` (`out/bench/2026-12-22-v0.5.1-fixed`); other numbers name
their script. Sections 8.1–8.4 were measured before section 7.17's defaults, with ForClim's 0.368 read as a hazard
(`stress_as: hazard`) and yew's library values; section 8.5 is on today's defaults.

### 8.1 Verification: does the code do what this document says?

**Invariants.** 17 of 17 hold exactly (bench run above):
- the do-nothing model scores zero;
- the stem ledger balances: to 0 for whole stems, 4e-16 relative for expected stems;
- class change conserves stems;
- a tiled run equals the untiled run, bins and individuals, closed and wrapped, 64×64 with 2×2 tiles: maximum
  difference 0;
- a restart from a checkpoint reproduces the run;
- batching over seeds or parameters equals solo runs;
- no density goes negative.

**Convergence.** 10 of 12 judged checks pass (same run):
- **Height bins against the closed-form growth curve.** Error falls with bin count at observed order 0.91: the upwind
  scheme is first order. With 40 bins the error is 3.8 m in mean height for a lone oak cohort.
- **Individuals' Euler step against the closed form.** Order 1.00; error 0.63 m with one substep.
- **Spread speed against Kot et al. (1996)'s minimum-speed formula on the discrete kernel.** Within 1.3% for the
  exponential and Gaussian kernels.
- **Self-thinning slope.** −1.29 to −1.75 against Reineke's −1.605, within 0.5 in six of eight cases. The two
  remaining cases, bins with ForClim's three-year slow-growth rule, report no slope, and the bench records them as
  failures. Why no slope was fitted has not been examined (GAP 8).

**Unit tests.** `uv run pytest`, 103 tests, cover:
- the ground contract;
- class change;
- compact against dense stepping;
- the slow-year ledger;
- edits and the planted diameter;
- the `dbh_growth` options;
- provenance (a test fails when a rule or constant that runs has no record);
- tiles.

### 8.2 Evaluation so far, failures included

The results in this section were made under the preset `weald-height`, the default before diameter growth (GAP 11).

**Synthetic gradient** (77 sites × 8 patches × 3 seeds, 800 years, bins, ForClim seed assumption; same bench run).
13 of 15 pattern targets are met. Met:
- all nine lowland British closed-forest checks: 28.7–64.8 m²/ha against at least 20;
- mesic stems: 959/ha against 200–3000;
- mesic top height: 40.6 m against 25–45;
- mesic leader: lime, a late broadleaf;
- cold-end leader: juniper.
Missed:
- **Mesic basal area: 63.6 m²/ha against 30–50,** about 25% above the top of the range.
- **Warm dry end: no forest at all.** So no drought-tolerant leader can be judged.

**Representations** (same run, mesic, warm and wet probes, 16 patches × 4 seeds, 400 years). Bins minus individuals,
in basal area:
- mesic: +0.14 m²/ha (seed sd 6.2);
- warm: +1.9 (sd 8.0);
- wet: +1.4 (sd 8.2).
The leader is the same, and the two representations agree within seed noise at these probes.

**The cap at equilibrium** (`tools/probe_cap.py`, individuals, 16 patches, 400 years, 3 seeds; the last 100 years):
- **Default.**
  - At the mesic probe, basal area is 60.2 m²/ha, with 76% of it in trees at the diameter cap.
  - At a dry British site (10 °C, 550 mm, 1 m), it is 37.1, with 81% at the cap.
- **Diameter keeps growing past the cap (`past_cap`).** Basal area goes to 175.4 and 100.7.
So closed-forest basal area is set by the cap (GAP 5).

**Real ground: the Humber squares.** Runs `out/humber-2026-12-22-fixed/`, on a wold
store whose riverbank class has 40 flood days and scour 0.03 a year.
- Tile and mosaic habitats give the same diversity, with 8–14 taxa holding at least 1% of basal area in every square.
- White willow is absent from the riverbank at the driest, most-floodplain and most-valley-floor squares. It returns
  when the bank is given full water.
- The bank holds 5–12 m²/ha against 30–68 for the square. Scour at 0.03 a year resets bank stands about every
  30 years, which would explain it; a run without scour has not been done. The bank results depend on those class
  values (GAP 4).

**Real stands: Scottish pinewoods, 1971 to 2018–22** (description, not validation). Seventeen open woods of the 1971
Caledonian pinewood survey are scored; nine others are set aside and unread.

*Practice run* (`tools/pinewoods/practice.py`, `score.py`). Mean absolute error
in native basal area:

| Prediction | MAE, m²/ha |
|---|---|
| no change | 9.36 |
| ×1.448, fitted on these same woods | 8.65 |
| weald | 9.31 |

weald's difference from "no change" has a 95% bootstrap interval of −2.96 to +2.17, so weald shows no skill.

*Separating test* (`tools/pinewoods/ledger.py`, outcomes written before running), on the
woods that thickened most:
- **Deaths are not the problem.** They run near 1.1% a year. Even with no deaths, Glentanar would reach 18.0 m²/ha
  against 25.0 observed.
- **Ingrowth is negligible:** at most 1.4 m²/ha anywhere.
- **Growth past the cap is not the answer.** Letting diameter grow past the cap closes those woods' gaps but overshoots
  pine of 50 cm and over by +9.2 m²/ha on average, and raises MAE from 7.98 to 12.04.
- **No single growth rate fits** both the woods that thickened and those that thinned.
These are development data; nothing was tuned to them.

### 8.3 Sensitivity to priors

**Prior ranking** (bench run above). Each assumed constant was set to the low and high end of its stated range at the
probes and two water-limited British sites. They are ranked by the number of sites whose leader changes, then by the
largest change in basal area over the seed sd:

| Rank | Constant | Largest change in BA | Where | Leader changes |
|---|---|---|---|---|
| 1 | `AWC_PER_M` 150 mm/m (100–200) | 32.5 m²/ha | British 0.5 m soil, low | 2 of 14 |
| 2 | `GDD_K` | 10.8 | British 0.5 m, low | 1 of 14 |
| 3 | `ALLOM_S` 1.2 m/cm (0.6–1.8) | 198.8 | warm probe, low | 0 |
| 4 | `LAI_CROWN` | 30.2 | warm, low | 0 |
| 5 | `X_MAX` 0.9 (0.85–0.95) | 17.4 | warm, low | 0 |
| 6 | `LAI_CLOSED` | 23.6 | warm, low | 0 |
| 7 | `EST_CAP` | 13.3 | warm, high | 0 |

- The allometry constants $S$ and $X_{max}$ move basal area most. Through the cap (section 7.6) they set how large
  trees can get.
- Water storage per metre of soil changes which taxon leads.
- Cold hazard, flood constants and seed half-saturation move nothing at these sites, which have neither frost kill nor
  floods.

**Not yet ranked:** the taxon traits (226 assumed values), flood days, scour and wetness on wold's class bundles, and
the structural choices (combination rule, drought index, height as the state). Some structural alternatives are
already bench variants. For example, with multiplicative combination, seven of the nine British sites fall below
20 m²/ha.

### 8.4 Limits

- **The cap.** Diameter is derived from height and stops at 0.9 of $h_{max}$.
  - Most closed-forest basal area is held there.
  - Big trees cannot thicken, which is what the pinewoods needed.
  - Simply removing the cap makes basal area run away.
  - A diameter state with an increment that declines with size is the structural alternative. It is not built.
- **No management or browsing.** The pinewoods' biggest misses were planting, felling and probable deer pressure,
  none of which weald models.
- **Soil water does not see the trees** (default index), and nothing links soil chemistry to growth.
- **Flood and riverbank values are priors** (GAP 4).
- **One growth curve per taxon.** No site productivity beyond the climate and soil filters.
- **Size of a stand.** A 200 m² stand is cleared whole by one patch reset. Stand size changes what the reset means.
- **Light.** Flat crowns in 1 m layers. No position. No side light unless `side_light = swap` (off): stands then swap light
  sideways with those of the eight cells round them, layer by layer (GAP 20). Every tree of a height gets its stand's mean light
  unless `light_spots` is set (off): each then keeps a spot of its own, brighter or darker, about the same mean (GAP 13).
- **Region.** Taxa are data, but some code still assumes north-west Europe: day length, the 46 m light column, lime's
  seed-set curve, Ellenberg units for base response, one leaf area all year (GAP 10).

### 8.5 Rules tried and left out, and losses that came with defaults

Bench: sixteen British places from wold (Met Office rain, store gb-01851de), 2 seeds, 300 years. Cell tests: one 250 m synthetic cell, 1,000 years, 3 seeds.

**Defaults and their losses.**
- **Slow-growth death 0.049 / 0.30.**
  - Norfolk's three dry years (1995, 1996, 1952 in a row) no longer take a third of oak, ash, beech and birch: 15 % of cover becomes 2.6 % in palimpsest's run.
  - **Loss:** stems at chalk, coast and dry_riverbank are 1.08–1.31× those under 0.368, a weaker self-thinning where shade is the stress.
  - Against Hülsmann's 197 reserve plots, weald still holds a third to a half of their stems over 4 cm (130–350 against a median of 777/ha), at twice their quadratic mean diameter. The shortage of 4–20 cm stems is open.
- **Yew measured.**
  - Yew falls from 8–17 % of basal area to 0–4 % at most places; this is right on fens and wet ground.
  - **Loss:** chalk 17 → 3 % and limestone 0, where real yew woods stand.

**Left out, with results.**
- **Wet-ground forms:** wet_rule `graded` (Jackson 1996 root profiles), `wet_combine: outside`, `wet_death`, and per-taxon saturation growth (Frye 1992). Each was tried against a table of six niche contrasts; the best got 2 of 6. Water alone does not make alder beat ash.
- **Spread of storm loss** (`storm_spread` with `PartedGround`): in the cell at gusts +10 and +15 m/s, the worst year rose 1.6–1.7×, and oak (0–2 %) and yew (12/28 against 12/30) did not move. Gales spare the middle storey, which closes the gaps.
- **Storm edge** (`storm_edge: new_gaps`): no effect at 25 m (palimpsest).
- **Oak measured:** oak stays at 1–2 % of basal area in the cell with or without beech. Oak's absence is not in its parameters.
- **A penalty for growing under one's own kind:** no European species has a field value at equal light, so none is built.
- **Mends for grouped trees in closed woods** (`bench_box/stands_cell.py`, closed start): under `bin_move: mean`, adding a slow-growing share per class (a class's mean growth stays far above the 0.03 cm/yr line, so closed pine stayed at 103 m²/ha) and splitting moves by growth spread (wide geometric classes absorb the spread and pine stayed at 102 m²/ha); under `bin_move: share`, moving shares across 10, 20 or 40 classes (pine thinned to 28–39 m²/ha against 63–83 for single trees). None matched single trees, so boxes and closed starts use `individuals`.
- **wold's rock table and new evaporation:** both left off as defaults.
  - The rock table wetted hard-rock uplands (pennine_moor −10 m²/ha), with no measurement to back it.
  - The new evaporation dried the fens in spring (alder 11 → 2 % at fen) while wold's fen refill is late.

**Not yet rerun.** Sections 8.1–8.4 were measured before 7.17's defaults. Their wet-place numbers also predate wold's corrected flood days.
