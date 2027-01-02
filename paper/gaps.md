# Gaps in the weald model description

Each gap is a choice the draft cannot yet justify. Each entry gives:
- **Unclear:** what is unclear;
- **Matters:** why it matters;
- **Settle:** what would settle it;
- **Move:** how far results could move, measured where we can.
Numbered as in `methods.md`.

## GAP 1. Individuals do not move trees when class fractions change
- **Unclear:** `Model.transfer` moves stems between classes for bins only. Individuals keep their trees and the stand
  takes the new area, so density changes with area.
- **Matters:** any run with changing habitats, such as rivers moving or land use, would differ between representations.
- **Settle:** a transfer of slots for individuals, or a rule that refuses changing fractions with individuals.
- **Move:** unknown. Every run reported here has static fractions.

## GAP 2. The ForClim bucket has no depth limit
- **Unclear:** the bucket is sized at 150 mm per m of soil depth with no cap. The static `awc` field caps depth at
  1.5 m.
- **Matters:** deep soils never dry, so drought cannot act there.
- **Settle:** a source for rooting-limited storage, or wold's water table.
- **Move:** `AWC_PER_M` alone, at 100 against 200 mm/m, moves basal area by up to 32.5 m²/ha at a British 0.5 m site
  (prior ranking, bench 2026-12-22-v0.5.1-fixed). The depth effect is not measured.

## GAP 3. Tracked water without a ground index has no spin-up year
- **Unclear:** with `water: tracked` and `drought_index: forclim`, weald starts the bucket full when the ground
  supplies neither index. SyntheticGround and TileGround provide `tracked_aet_pet_tm` for the requested draw.
  SyntheticGround uses the previous year's weather and TileGround repeats its climate. Both keep this spin-up
  through Patched and PartedGround. If only `aet_pet_tm` is available, as on LandsimGround, weald keeps that
  index under `forclim_draw="forclim"` and raises an error for other draws.
- **Matters:** at 120 mm/year, 10 °C and 1 m depth a full January bucket gives
  0.347148 against 0.117086 after a dry year (building, `test_tracked_draw_keeps_previous_dry_year`).
- **Settle:** pass the previous year into the tracked path.
- **Move:** unknown. No reported run uses this path.

## GAP 4. Where does flood harm begin?
- **Current rule:** section 7.17 uses separate flood and saturation limits. The old 60-day line
  survives under `wet_rule="weald"`. The historical results below concern that earlier rule.
- **On wold's ground no flood limit is likely to matter** (building, `experiments/flood_range.yaml`).
  wold gives every floodplain 2.2 flood days a year and every bank 2.0. The least limit is 3.5, so
  nothing acts: doubling every limit, or a low or high limit from Glenz (2006), leaves every wood the same.
  Days by river would not change this. April to September has 11 % of them, about 9 days at the wettest
  basins, and the low and high woods part only from 10.
- **From there up the range matters.** The two woods differ by 7 points of trunk share on floodplain and 20 on banks at 10
  days, 30 and 63 at 40 (run again on the preset of 1 January 2027; nothing above changed). The choice of limit is open.
- **Entry does it, not death.** A kind past its limit never comes in. With flood deaths off the two woods
  stand as far apart. The death rate has no source.
- **Taken out:** `flood_floor`, `flood_downy_share`, `oak_flood_band`, `flood_square` and `fnr_willow`. Their records
  below stand, and run at 243eeb7.
- **The live question** is how long the soil stays wet. Water within 0.3 m in one spring month already bars all
  but alder, white willow, pine and birch. wold counts days a river is over its bank, not water left lying.
- **Evidence for annual flood limits** (days, from british15 and riparian). Dister (1983) gives
  the lowest occupied sites for white willow (190), pedunculate oak (97), ash (35–40) and
  hazel (3.5). Occupancy cannot tell us when trees start dying. Primary verification of the FNR
  Auwald guide (Roeder et al. 2021, FNR Bestell-Nr. 1.146, §4.3 p. 29 & Tabs. 4–5 pp. 33–38)
  confirms its five expert classes measure summed annual flood days over the whole year:
  beech (Class 1: 2–8 d), silver birch and pine\* (Class 2: 7–40 d), downy birch\* and aspen\*
  (Class 3: 15–60 d), pedunculate oak and *U. laevis*/*U. minor* (Class 4: 90–150 d), and
  alder\* and white willow (Class 5: ≥180 d). Footnote `*` marks waterlogged rather than active
  river-floodplain sites. Wych elm (*Ulmus glabra*, modelled by british15) is absent from FNR
  Tables 4–5, so its default 120 d limit was misassigned from *U. laevis*/*U. minor*; goat
  willow (*Salix caprea*, 37 d) is also absent and borrows Class 3. In `british_more`, crab
  apple (*Malus sylvestris* agg.) is Class 3 (15–60 d) and cherry (*Prunus avium*) Class 1
  (2–8 d). Glenz (2006) Fig. 2 concerns individual floods as shares of a growing season; its
  extraction remains open in FergusFettes/swarm#24 (Dister/Rhine bibliography overlap check in
  FergusFettes/swarm#27). Those single-flood shares alone cannot give annual hazards.
- **Building** (`experiments/flood_seedlings.yaml`). Under `seedling_stage=True` (used by
  `boxes`), seedlings sit in `state["sdl"]` for 3–12 years (lowland) or 9–56 years (hill)
  taking zero flood or saturation mortality (`seedling_flood="none"`, default). After a single
  dry year followed by 24 consecutive years of 200 flood days and six saturated months,
  `none` still recruits 4,811–4,900 stems/ha (500–544 beech/ha) and keeps 356–456 stems/ha
  (1.88–2.32 m²/ha) alive at year 24. The opt-in `seedling_flood="hazard"` applies immediate
  annual `exp(-WET_HAZARD * beyond)` to `sdl` (even when `wet_years > 1` holds back adult
  deaths), cutting 150–200 d + 6-month recruitment by 88–89% (to 533–611/ha, beech 0–33/ha);
  `seedling_flood="gate"` multiplies `sdl` by the annual wet/flood entry gate, cutting 200 d
  + 6-month recruitment to 0.0 on all three seeds (and 150 d + 6-month to 11.1–22.2/ha alder
  alone). Across 100-year rank-matched FNR variable floodplains (`individuals`, lowland,
  `fnr_checked`, `direct_or_flood`, paired over 3 tree seeds × 3 histories): `gate` vs `none`
  under independent floods on drained lower hardwood cuts pine by 66.4–73.7 points and beech by 3.6–8.2, lifting oak
  +65.5–69.4 and alder +10.8–14.7 points (trunk area −9.70 to −21.91 m²/ha, stems −22 to
  −237/ha); under variable tercile saturation it cuts pine by 28.3–34.5 and beech by 5.9–9.5
  points, lifting oak +35.6–42.5 and alder +4.0–11.5 (trunk area +1.79 to +5.52 m²/ha, stems
  −30 to −359/ha); on softwood banks it removes oak (−25.3 to −36.8 drained, −11.4 to −18.8
  variably saturated), leaving 100% alder. On a 1% lower hardwood riparian strip (annual
  scour 0.03) fed by a 99% upland wood via 2Dt dispersal, `none` lets upland pine take
  92.3–98.8% of the strip; `gate` cuts riparian pine by 92.4–98.8 points to 0% and lifts oak
  by 90.7–98.0 points (stems −1,893 to −2,091/ha, area −19.32 to −25.34 m²/ha) with bit-identical
  upland stands. On drained middle hardwood banks with independent floods, pine changes
  by −3.68, −3.10 and +3.79 points in seed order.

  A flood beyond 37.5 days clears the 10-year ash seedling bank under `gate`. At year 100,
  ash has zero trunk area on variably saturated hardwood banks under both independent floods
  and wet spells. On drained lower hardwood banks its shares are 0%, 0% and 1.38% under
  independent floods and 0.15%, 0.50% and 0.53% under wet spells (seeds 1–3). Frye & Grosse's
  120-day entry rule (`flood_entry=True`) adds 7.5–29.4 points of ash and 6.4–16.9 of lime
  under independent floods there. On variably saturated lower hardwood banks, `hazard` gives
  ash 12.89%, 6.85% and 3.58% under independent floods (+12.39, +2.38 and +3.47 points
  against `none`) and 0.21%, 6.33% and 1.33% under wet spells. It cuts beech
  (−6.1 to −11.0 pts middle, −0.1 to −5.4 lower independent, −7.3 to −8.5 lower spells) but
  leaves upland pine at 92.1–98.6% on the strip because adult `WET_HAZARD/WET_RAMP_DAYS` is
  shallow at 20–40 d. Longer hill residence (`seedling_end="hill"`) amplifies both modes, and
  `bins` matches `individuals` in direction and scale. Both modes are priors; species-specific
  seedling submergence survival awaits FergusFettes/swarm#24 and #41.
- **Building** (`experiments/flood_wet_persist.yaml`). Under `wet_days="score_or_flood"`, skipping
  `sat_lim_repeated` leaves alder at 180 d, barring it completely at six saturated months (183 d:
  0.0% alder, 22.1–23.4 m²/ha). The optional `wet_days="direct_or_flood"` keeps alder's 183 d
  repeated-season limit (restoring alder to 47.1–48.3%, +5.82–7.70 m²/ha, matching `direct`
  exactly at 0 and 4–6 months) while raising saturation tolerance to at least the selected
  `flood_lim`. Paired with `flood_limits="fnr_checked"`, this restores oak (+24.9–36.5 points)
  and ash (+31.3–49.7 points; area +12.8–19.3 m²/ha, stems −106 to −268/ha) at one saturated month (0–35 flood days)
  and oak (+56.4–64.2 points) at 1–3 saturated months (40–60 d) with zero wych elm (against
  45–55% elm under `library` at one saturated month and 40 d,
  70–74% at three months and 98 d), and lifts oak from 0% to 64.9–73.7% on the 1% riparian
  strip (`rare_class`, 300 yr, annual scour 0.03) with 1–2 saturated months (+1.47–3.75 m²/ha). Adding multi-year
  adult persistence (`wet_years=3` vs 1) retains +6.64–14.83 m²/ha at year 2 and
  +2.58–7.46 m²/ha at year 7 of grown-wood 98–120 d shocks with 0–1 saturated months (in `individuals`,
  confirmed at year 2 at +1.55–16.79 m²/ha, while year 7 spans −0.18 to +5.94 at 120 d and −0.15 to +13.86 at 98 d). Across rank-matched 100-year FNR regimes (3 tree seeds × 3
  histories), both flood orders use the same cells and annual values. Under `direct_or_flood`
  with saturation following flood terciles, wet spells reduce ash on the middle hardwood
  bank by 0.85–4.45 points with `wet_years=1` and 5.05–7.19 with `wet_years=3`. On the lower
  hardwood bank the corresponding changes are −2.27 to +0.93 and −9.42 to −6.40 points.
  With three-year persistence, oak gains 5.34–10.63 points across these two banks but loses
  11.03–12.54 on drained softwood banks. Each range spans three tree seeds after averaging
  paired differences over histories. Persistence length remains a prior. Single-flood and annual
  limits await FergusFettes/swarm#24, #27 and #41.
- **Building** (`experiments/flood_willow.yaml`). Under `fnr_willow`, goat willow’s
  waterlogging score gives 25.36 days in place of the 37 borrowed under
  `fnr_checked`. On drained banks at 30 flood days this cost goat willow
  9.58–11.57 points of trunk area after 20 years and 0.95–2.05 after 100.
  Annual flood tolerance remains a prior (FergusFettes/swarm#41).
- **Building** (`experiments/flood_birch.yaml`). Applying the two birch class
  midpoints separately to equal seed offers under `fnr_checked` cost birch
  1.79–1.90 points of trunk area averaged over 24–30 flood days and added
  0.94–1.50 over 31–37 after 100 years on drained banks. One saturated
  month erased both changes under `direct`. The mix of offers is unknown.
- **Building** (`experiments/flood_oak.yaml`). Tapering oak entry over Class 4 instead of
  cutting it off above 97 days raised oak’s share of trunk area at 98 days by 51–56 points
  with `fnr_checked` and 22–30 with library limits after 100 years on drained banks.
  At 97 days oak lost 2–6 points with `fnr_checked`. One saturated month barred oak
  under both rules. The expert class gives no measured entry curve.
- **Building** (`experiments/flood_floor.yaml`). On synthetic banks without saturated months,
  12 flood days cost 22–29 m²/ha under the old rule against zero days. The current difference
  was −0.86 to +2.25. A 20-day minimum restored beech (+18–23 points of trunk area) with
  little change in total area. At 98 flood days lowering elm's limit from 120 to 90 cost
  14–16 m²/ha. The real wet sites still depend on GAP 15.
- **Building** (`experiments/flood_entry.yaml`). At 98 flood days, letting seedlings enter
  through the 120 days survived in Frye and Grosse (1992) raised oak's share by 27–34
  points with no saturated months. At 40 days ash gained 19–30 points.
  One saturated month removed the effect unless the
  saturation rule also used single-season trials. This gives no adult death threshold.
- **Building** (`experiments/flood_joint.yaml`). At one saturated month and 98 flood days,
  raising the flood entry limit added 5–11 points of oak where the trial informed saturation
  at entry only (`wet_days="trial_entry"`). Applying it to adults too gave 29–31 points.
  At three months the same comparison gave under one point against 26–28. The larger
  gains depend on assuming adult tolerance from seedling survival.
- **Building** (`experiments/flood_adults.yaml`). After a century on drained banks,
  seven years at 98 flood days per year left 4.90–7.64 m²/ha more trunk area
  when adult flood hazard rose quadratically (`wet_ramp="flood_square"`) with
  excess days. With three saturated months the gain fell to 0.17–0.79 and
  with six it vanished. Both curves share the same full-stress alder calibration.
  The intermediate shape remains a prior.
- **Building** (`experiments/flood_fnr.yaml`). The optional `flood_limits="fnr_checked"`
  replaces misassigned wych elm (`120 -> 11.0` d, its `wet_limit_sat` from Niinemets &
  Valladares 2006) and applies primary FNR class midpoints for combined birch (`30.5` d),
  pine (`23.5`), aspen (`37.5`), crab apple (`37.5`) and cherry (`5.0`). On steady banks
  without saturated months, removing elm lifts oak by 25–32 points at 40–60 flood days
  (trunk area −5.6 to −7.8 m²/ha) and shifts 98–120 d to alder (+28–32 points) and white
  willow (+37–42 points; area −13.7 to −16.6 m²/ha), with `flood_entry=True` at 98 d now
  raising oak by 54–58 points (+7.9–11.4 m²/ha). With the default `wet_days="direct"`, one or more saturated months mask the
  change from bare ground, but on grown stands hit by 7 yr of 98–120 flood days `fnr_checked`
  still costs 5.4–10.5 m²/ha at 0 months and 2.5–6.7 m²/ha at 1 month, while `flood_square`
  retains 6.25–11.51 m²/ha at 0 months. Under one set of Gamma histories (seed 2021), scaled to FNR Table 1 means and
  approximately tuned to its 30-year peaks (upper and middle 100-year maxima 60.9 and
  67.7 d against 30 and 47 d), `fnr_checked` cuts elm by 13–16 points even in the middle hardwood floodplain
  (mean 9 d/yr, zero difference under steady 9 d/yr) and 35–36 points in the lower hardwood
  floodplain (mean 20 d/yr). On the built-in 1% riparian strip bench (`agreement.rare_class`,
  40 d, 300 yr), `fnr_checked` removes elm (36–49% to 0%), lifting oak (+24–33 points), white
  willow share (+10–16 points) and white willow cell persistence (1–3 extra cells of 64
  across three seeds). Taxa per cell rise by 0.0156–0.0469 while riparian trunk area falls by 2.2–2.7 m²/ha.
- **Building** (`experiments/flood_bounds.yaml`). A mean and a peak leave the size
  of the elm effect uncertain. At 9 days/year with a maximum of 47 days per 30-year block,
  we changed only elm (120 to 11 days) on drained banks. After 90 years elm lost
  1.4–3.8 points across nine pairs when the remaining days were spread evenly,
  and 12.6–17.9 when packed into five more years. With steady 9 days it lost
  nothing. At 100 days/year and a 195-day peak, spreading cost 43–52 points
  and packing cost 4–18. Here even the old limit is exceeded in half the packed
  years. Neither pattern estimates how often real banks flood.
- **Matters:** this, with wold's class values, decides riparian woodland. In a wold trial on Newark's bank, basal area
  went from 56 m²/ha at 0 flood days to 18 at 12 (a 100-year wold trial on the bank at Newark).
- **Settle:**
  - a lethal-duration table by taxon. The Environment Agency 2009 flood-storage report, Table 4.1, gives 20–150 days by
    wood type; its own source is secondhand.
  - check annual limits and the slope past them against repeated floods.
- **Move:** on the Humber bank, 0.04–1.6 m²/ha with flood hazard against more without it, on a store with 40
  flood days (`out/humber-2026-12-22-fixed/`).

## GAP 5. Height is the state, and diameter stops at 0.9 of h_max (preset `weald-height`)
- **Unclear:** under `weald-height`, weald grows height and derives diameter. To keep the inverse finite, diameter is
  frozen past $X_{max}$ = 0.9 (assumed, range 0.85–0.95).
- **Matters:**
  - 76–81% of equilibrium basal area sits in capped trees (`tools/probe_cap.py`);
  - big trees cannot thicken;
  - `ALLOM_S` and `X_MAX` are 3rd and 5th in the prior ranking, moving basal area by up to 199 and 17 m²/ha.
- **Settle:** the default now grows diameter by ForClim's increment (section 7.5). The gap stays for runs under the
  preset.
- **Move:** removing the cliff alone moves mesic basal area from 60.2 to 175.4 m²/ha.

## GAP 6. Every live tree gets 0.5 cm of diameter added
- **Unclear:** `rates.dbh` adds 0.5 cm for any $h > 0$. The record for $H_0$ says ForClim's recruits enter at 1.27 cm.
- **Matters:** small trees' basal area and crowns, so shading by saplings.
- **Settle:** find where the 0.5 came from in landsim, or set it to ForClim's value with a source.
- **Move:** unknown. Small at stand level: a 0.5 cm stem has 0.2 cm² of basal area.

## GAP 7. A stand-replacing reset on a 200 m² stand
- **Unclear:** the 300-year reset (Huber's shifting mosaic) clears a whole stand. On 200 m² pinewood plots, 15% of
  plots are cleared over 50 years.
- **Matters:** stand size changes what the reset means, and patch size was not part of Huber's calibration as weald
  uses it.
- **Settle:** an interval per area, or a partial disturbance.
- **Move:** unknown for the pinewoods. The bench's disturbance-interval variants (100–1000 years, none) move mesic
  basal area. Not tabulated here.

## GAP 8. Two self-thinning cases fit no slope
- **Unclear:** bins with `slow_growth_forclim` report no slope, for beech and for birch.
- **Matters:** self-thinning is a pattern weald is judged by, and the default rule is the one that fails.
- **Settle:** look at the stand trajectories in that suite.
- **Move:** none on other results; a hole in verification.

## GAP 9. Half the shared bucket is unchecked across the two codes
- **Unclear:** the ForClim one-layer buckets agree on wold’s synthetic test with one step per month in both codes. With four steps in wold and one in weald the largest index difference is 0.0059 (FergusFettes/wold#120). Nothing checks the 0.3 m top layer, the 0.4 open-ground demand or Thornthwaite PET between weald and wold.
- **Matters:** the two-layer drought indices and every tile run rely on weald's copy matching wold's.
- **Settle:** extend wold's agreement test to the two-layer stores and the PET.
- **Move:** none if the copies match; unknown otherwise.

## GAP 10. Code that still assumes Britain or north-west Europe
- **Unclear:** taxa and ground are data, but some code fixes values or curves that hold only in the region it was
  built for.
- **Matters:** a second taxon library or region would get wrong results without an error.
- **Settle:** the fixes in the table; then a second library run against its own published patterns.
- **Move:** unknown outside the tested range; nothing below changes a British run.

| Thing | What breaks elsewhere | Fix | Size |
|---|---|---|---|
| Thornthwaite day length (`water.sunlight`): table 45–50 N | south of 44.5 N and the southern hemisphere: was clamped to 45 N, wrong PET; now refused. Held at 50 N poleward, as ForClim, so day length is too short in summer north of 50 N, Scotland included | day length from solar declination (within 0.03 of the table at 45–50 N), or the full Thornthwaite–Mather table | small |
| Light column: `h_top` 46 m (bins), 48 layers of 1 m (`N_LAYERS`) | taxa taller than 46–48 m: bins stop at 46 m; individuals above 48 m all share the top layer, so height above it makes no difference to light. No error | size both from the library's largest `h_max`, or refuse a library that exceeds them | small |
| Lime's seed-set curve (`LIME_P`, under `seed_warmth: pigott`) | applies to any taxon with `tw_seed > 0`; fitted on Central England daily temperatures (HadCET), July–August by name, so wrong months in the southern hemisphere | a per-taxon switch, and the warm months taken as the warmest two | small |
| `tx_flower` and summer named as July–August (`contract.FIELDS`) | southern hemisphere | warmest two months | small |
| Default library `british15` (`run/runner.make`, `cli.py`, `recipes/forclim-like.yaml`, bench) | a recipe without `taxa` silently gets British trees | require `taxa` outside the bench | small |
| Base response on Ellenberg R (`ellenberg_r`, 1–9 from base status) | Ellenberg values exist for central European flora only | a base-tolerance trait on a neutral scale, Ellenberg as one source | medium |
| Leaf habit: one `cast` per taxon, all year | evergreen against deciduous shading, and raingreen or drought-deciduous trees, are not distinguished; the drought index counts every month at or above 5.5 °C | a leaf-season factor on light and water demand | medium |
| Thornthwaite PET (SyntheticGround default) | temperature alone sets demand; unchecked outside temperate climates | supply PET from the ground (wold already does), or Penman–Monteith when radiation and wind exist | medium |
| Soil water: 150 mm/m, no depth limit (GAP 2); 0.3 m top layer | soils of other texture; deep tropical or arid soils | `awc` per class from the ground | small, already a field |
| Cold and warmth limits from monthly means (`tcmin_*`, `twmin_est`, 5.5 °C degree days) | climates where frost timing, not the coldest month, limits trees (late spring frost); tropical trees with no cold limit work only if their traits are set below any value | a frost-event driver from daily data | large |
| Patterns and bench sites | British and Swiss ranges only | patterns per region with the library | medium |
| Stand-replacing reset every 300 years (Huber's Swiss mosaic) | fire-driven or storm-driven regions | a disturbance regime from the ground | medium |

## GAP 11. Results made under the former default
- **Unclear:** section 8 was measured under `weald-height`. Under the default (diameter growth, ForClim foliage and
  light response), pure stands, the gradient and the pinewoods all move.
- **Matters:** every number in section 8 except the convergence orders.
- **Settle:** rerun section 8 under the default.
- **Move:** on the bench gradient, mean basal area 19.5 → 16.5 m²/ha, forested sites 25 → 29, British closed forest at
  0.3/0.5/1 m soil 2/3/9 → 8/7/9 of 9. Pure Scots pine reaches 84 m²/ha, against 60 in whole ForClim and at most 56.5
  in unthinned Norwegian plots (Kuehne et al. 2022 Table 1); weald's establishment fills a stand at once, ForClim's
  admits at most 5 saplings a patch a year and pine only above 30% floor light.

## GAP 12. Too few small stems
- **Unclear:** why weald holds 130–350 stems/ha over 4 cm, against a median of 777 in Hülsmann et al. 2018's 197 unmanaged reserve plots, at twice their quadratic mean diameter (43–57 cm against 25).
- **Matters:** stand structure, shade on the floor, and any comparison by stem counts.
- **Settle:** compare ingrowth and 4–20 cm deaths with the reserves.
- **Move:** basal area is already inside the reserves' range, so mainly stems and Dq.

## GAP 13. Young oaks arrive but oak loses ground
- **Unclear:** how many young oaks a m² of oak crown gives. Since 1 January 2027 the preset takes 0.0016, 0.0046 and 0.015 a year past 1.3 m at its low, middle and
  high ends (Fergus's choice; 0.0012, 0.002 and 0.0028 before, the counts in the older trials below). A sum from
  acorns gives 0.065. Ash's 0.52 is the top of its own count, on a guessed crown near; middle beside middle it is 0.11.
- **Matters:** oak is the commonest British broadleaf.
- **Cause, on today's rules: few young oaks arrive, and most of those die small in the shade** ([building runs](../experiments/light_spots.yaml), ordinary gales,
  three woods, three paired seeds, years 300–600). Old oaks die no faster than ash or beech, but only 4–8 % of the oaks over 15 cm that go are replaced (ash 98–117 %).
  Oak brings 0.0003 young a year past 1.3 m per m² of its crown, ash 0.011–0.013. Of those, 4–7 % of oaks and 9–10 % of ash reach 7 cm.
  From 7 to 30 cm oak does no worse than ash. Ash can afford these deaths and oak cannot. Browsing, disease and seed from outside are off.
- **No mend tried brings it back, inside the evidence or past it** (same runs). "Uneven" below is `light_spots` 0.05, off by default: light varies by about 75–80 % inside
  these stands, past the 5–45 % measured in oak stands unless those were much lighter (at 15 % light it would be about 45 %). Share of lost oaks over 15 cm replaced, and oak's trunk at 600 over that at 300 (0.8 counts as holding):
  - as it stands: 4–8 %, 0.23–0.36.
  - uneven light: 10–21 %, 0.19–0.29. At the measured spread (`light_spots` 0.02, about 45 %) the trunk ratio is 0.16–0.28; stems over 15 cm were not counted there.
  - oak's count at its top, 0.015: 23–33 %, 0.27–0.41. With uneven light too: 39–46 %, 0.26–0.47.
  - ten times the middle count (0.046, past the top of the counts): 52–54 %, 0.42–0.51. With uneven light too: 71–77 %, 0.51–0.61.

  The other lack is the deaths of small oaks: with none under 20 cm dying of shade or slow growth, oak takes 94 % of another wood
  ([runs](../experiments/night_hazel_oak.yaml)). That is a knock-out and no candidate.
- **Why uneven light fails.** weald gives every young tree its stand's mean light, which sits near oak's bar. Spread to the top of the measured range (0.02, about 45 %),
  mean unchanged, it lets 1.5–2.4 times as many oaks past 7 cm, and oak's share at 600 rises on 1 of 9 pairs (−2.35 to +0.64 points). Spread past it (0.05, about 75–80 %) it lets
  2.7–4.6 times as many past 7 cm and ends oak's lag behind ash between 1.3 and 7 cm, and oak's share rises on 3 of 9 pairs (−1.89 to +0.51 points). At 0.05 more small trees live, the floor
  darkens from 4.0–4.4 to 3.2–3.9 %, and no more oaks reach 1.3 m. That the darker floor is what stops them is inferred: no run held the floor fixed.
- **Felling does not add to it:** with 1 % of the ground felled a year oak ends under 0.3 % at the middle count, and at the top count with uneven light under 0.1 % in the two wet woods
  and at 1.3–2.9 % in the lowland.
- **The main case is the middle** (1 January 2027): every kind at one ruler's middle, with the low and the high end as its range. A run still names its own. Runs
  before that day keep the end they name. Its numbers come from two storm woods, Halliku and Labbra, with pine from the Causse Méjean and beech set by hand at 0.3. One Swedish inventory of ash and beech, seen with guessed crowns and years, is the only check that favoured it.
- **Oak is off that ruler since 1 January 2027** ([counts](../experiments/oak_number.yaml), [change](../experiments/oak_preset.yaml)). Its number rests on two storm woods where oak led before, Labbra and the
  French gaps of 1999, and ash's and elm's on Halliku, so oak's ratio to them is no longer one wood's. The middle was chosen after both counts had been seen. The French paper has 344 oaks a hectare in its text and 716 by its
  tables; by the text the middle is 0.0032. How much oak crown stood near is guessed in both woods. No independent count has judged it. The preset's name became `boxes@1cf1b502` (`boxes@ec07d919` since birch's leaf changed, GAP 17); `boxes@c9e2930c` and earlier names hold the old oak,
  and did not cover the young numbers at all. `young_oak="old_middle"` (or `old_low`, `old_high`) puts it back.
  Lime, juniper, holly and yew are still guesses, and lime's middle, 0.05, lies under both its ends: for lime low to high is no range.
- **What the new number does** ([runs](../experiments/oak_preset.yaml), building, the preset's middle, year 600, old to new on the same seeds). Two dry 10 km boxes gain most, five seeds each: Wicken 1.4 to 2.7 m²/ha
  (3.0 to 6.1 % of trunk) and Breckland 0.70 to 1.7 (1.5 to 3.6 %), chiefly at pine's cost. With the uncounted kinds on oak's drought slope oak has under 0.3 m² in both. Fylde, Lakes and Rannoch keep under 0.05.
  Trunk is still rising at 600 in both dry boxes, as it was at the old number (new ×2.1 and ×1.2 from 300 to 600, old ×2.6 and ×1.2). They start bare, and oak comes late.
  At Wicken beech now leads on all five seeds, by 0.05 to 1.5 m² over alder; before, pine led two and beech three. The lead changed
  because pine lost (−1.2 m², on every seed), not because beech gained (−0.6, and up on one seed). **Where oak gains most the wood ends with less trunk:** −0.5 m² in all at Wicken (1.2 %) and
  −0.4 at Breckland (0.8 %), down on all ten seeds; elsewhere the mean moves by 0.4 % or less. Why is not shown.
- **On the benches, where oak is sown, it still loses over half its trunk from 300 to 600 on the mean of three seeds,** at every end: middle 4.6 to 1.7 m²/ha in the lowland and 3.9 to 0.9 in the Lakes. Low to high moves every kind, so it is not oak's range.
  Oak's 0.015 alone does the same with waiting deaths up (`young_p0` 0.30, ×0.32) or as measured (×0.41).
- **Opening gaps with the advancing storm edge costs oak more than it gains** ([building runs](../experiments/oak_advancing.yaml), three paired seeds per wood).
  This optional rule counts sway once. Compared with ordinary gales it fells 134–227 more stems per hectare over 600 years.
  Oak falls from 5.89–10.00 % of trunk at year 300 to 0.44–1.67 % at 600 with beech, and from 6.24–7.81 % to 0.64–0.80 % without.
  At 600 that leaves oak 0.53–1.45 percentage points below ordinary gales with beech and 0.18–1.99 below without.
  Ash holds 48–52 % with beech and 61–65 % without.
  Giving oak alone the new risk costs it 0.19–1.83 points across the six pairs. Giving only its neighbours the new risk moves oak
  by +0.02 to +0.56 points with beech and −0.18 to +0.31 without. Losing oak to wind also costs the wood seed.
  With the new risk on all trees, 12–32 % fewer acorns land and 5–18 fewer oaks per hectare reach 1.3 m.
  That explains the extra loss under stronger wind. The earlier light trials below bear on why oak declines even under ordinary gales.
  The storm fit rests on pine and spruce. How often oak falls remains uncertain.
- **Under the same advancing edge, jays still help oak early on bare ground beside a wood** ([same runs](../experiments/oak_advancing.yaml)).
  At year 100 carrying 1 % of the crop adds 0.19–0.42 points of oak against no birds, and carrying 10 % adds 2.08–3.45.
  At 600 the lower rate costs oak 0.24–0.64 points. At the higher rate the change runs from −0.30 to +0.92 points and beech holds 83–87 %.
  Jays also carry beech nuts. Neither guessed rate gives a lasting gain on all three seeds.
- **On today’s middle count, more felling still costs oak** ([building runs](../experiments/oak_jays.yaml), three paired seeds).
  On the moist bench under ordinary gales, oak falls from 7.5–10.6 % of trunk at 300 years to 1.3–2.8 % at 600.
  Without beech it falls from 8.8–9.5 % to 1.0–2.8 %. With beech, stronger storms leave no oak standing at year 600
  in any of the three runs, a loss of 1.28–2.77 percentage points. Without beech the loss is 0.98–1.78 points, and one of the three runs also ends with no oak standing.
  Across all six pairs, 1.31–1.82 times as many oaks reached 1.3 m per acorn landed,
  but only 29–40 % as many acorns landed. The stronger rule counts sway twice.
- **Jays give oak a head start on bare ground, and beech a lasting one** ([same runs](../experiments/oak_jays.yaml)).
  Carrying 10 % of both crops adds 0.99–3.72 points of oak trunk share at year 100 against no birds.
  At 600 the difference runs from −1.58 to +1.81 points and beech holds 81–86 % of trunk.
  Leave beech nuts to spread locally while jays still carry acorns and oak gains 1.87–3.37 points
  (0.87–1.55 m²/ha) against carrying both. At 1 % carried the sign varies. Both rates are guesses.
  Seed trees remain next door throughout, so the new trees need not replace themselves.
- **Directing bird caches toward open ground lifts oak strongly at the edge, but not in forest gaps** ([building runs](../experiments/oak_directed.yaml), three paired seeds, opt-in `bird_target="light"|"open"`, off by default).
  On the bare strip beside seed trees at 10 % carry with beech left local, weighting jay landings by floor light (`light`) raises year-600 oak share from 2.35–5.59 % to 6.43–11.68 % (+4.08 to +6.09 points, +1.83 to +2.82 m²/ha), and weighting by floor light squared (`open`) raises it to 9.34–15.97 % (+6.06 to +10.38 points, 14.6–25.9 oaks/ha).
  Directing rooks too (`both_local_high`: 10 % of acorns by rooks, 9 % by jays and 81 % local, conserving in-domain carried acorns instead of discarding shaded landings) lifts year-600 oak from 7.72–13.38 % (`uniform`) to 11.38–20.68 % under `light` (+0.16 to +7.30 points) and 13.06–25.16 % under `open` (+5.34 to +11.79 points over uniform rooks, +10.31 to +24.75 points over no birds).
  When jays also direct beech nuts at 10 % carry, beech holds 81.20–88.14 % (`high_light`) and 81.67–85.87 % (`high_open`) of trunk at year 600 with jays alone (oak 1.88–2.93 % and 1.36–3.85 %), and 79.08–85.27 % (`both_high_light`) and 78.42–86.19 % (`both_high_open`) with directed rooks too (oak 3.07–5.89 % and 3.60–7.41 %).
  At 1 % carry with beech left local (`local_low`), directing jays moves year-600 oak by −0.0003 to +0.79 points (`light`) and −0.0032 to +1.02 points (`open`), ending at 0.86–3.54 %.
  Inside closed 2 km woods under ordinary gales, directed jays move oak by −0.35 to +0.93 points.
  Inside 1 %/yr stand-clearing gaps sparing stems under 5 m, directed jays raise cumulative oak recruits by 30.5–82.2 % (+11.28 to +34.55/ha under `open`), yet year-600 oak stays at 0–0.11 %: no oak stands in all six `light` runs or in four of the six `open` runs (0 stems/ha, 0 % trunk), while the other two `open` runs each retain 0.1736 stems/ha (0.0015 % of trunk without beech, rounding to 0.00 % at two decimals, and 0.1084 % with beech).
  Directing beech too into gaps (`lakes gaps_high_open` against `gaps_off`) raises beech by 41.72–53.13 points to 70.12–84.72 % (oak absent in two seeds, 0.23 % and 0.35 stems/ha in the third).
  These pooled whole-wood summaries (half of which exclude beech) do not establish why oak still fails in gaps; one hypothesis is that with 90 % of acorns staying local, the extra directed recruits (48–96 cumulative oak recruits/ha across the whole wood against 10,750–17,891/ha for ash) remain too few against ash (and beech where present).
  The carrying shares and light exponents are priors, and the edge source columns stay connected throughout.
- **Earlier storm and edge trials used the old middle count of 0.002.**
- **Stronger storms also cost oak its seed supply** ([building runs](../experiments/oak_edge.yaml), three paired seeds, middle counts).
  On the moist bench oak falls from 5.8–8.5 % of trunk at year 300 to 0.8–2.2 % at 600 under the preset. Without beech it falls from 5.8–7.5 % to 0.6–2.0 %.
  With the stronger gust rule tried for GAP 19, the wood with beech produces 1.64–1.75 times as many young oaks past 1.3 m per acorn landing,
  but only 27–34 % as many acorns land. No oak remains at 600. Without beech, oak loses 0.59–1.08 points against the preset and ends below 1 %.
  Neither wood receives outside seed. The stronger rule counts sway twice (GAP 19), so it serves only as a what-if.
- **Restoring acorns brings back young oaks but little trunk area** ([building runs](../experiments/oak_replay.yaml)).
  Under stronger storms each stand received the acorns that landed there in the same year under ordinary gales.
  Over 600 years another 10–16 oaks a hectare reached 1.3 m with beech present and another 12–17 without it.
  That brought recruitment back to about the ordinary level (0.35–3.65 more oaks per hectare). Yet oak gained at most
  0.035 percentage points of trunk area over stronger storms alone. With beech present, the average trunk area per
  surviving oak at year 600 corresponded to a diameter of 3–9 cm against 70–117 cm under ordinary gales.
  Only one to three oaks survived on the 5.76 ha with the restored crop, against three to five under ordinary gales.
- **Oak benefits when wind fells its neighbours, but loses more when wind fells oak too** ([building runs](../experiments/oak_wind.yaml)).
  Keeping oak on ordinary gales and applying the stronger rule to all other trees raised oak’s share at year 600 by
  0.60–0.87 percentage points with beech and 1.43–3.10 without, compared with ordinary gales throughout.
  Oak itself gained 0.16–1.07 m² of trunk area per hectare. Even so, its share fell from 7.4–10.5 % at year 300
  to 1.7–5.1 % at year 600. Applying the stronger rule to oak alone left no standing oak
  in five of six runs. Four oaks survived in one wood without beech (0.83 % of trunk area).
  These differences include the effect of losing seed trees. The stronger rule is a diagnostic trial (GAP 19).
- **Jays help oak reach bare ground beside a wood.** On a made-up strip with oak, ash, birch and beech at one end, carrying 10 % of the crop
  adds 1.6–3.7 standing oaks a hectare on the bare side by year 100. Oak gains 0.36–1.73 points of trunk, beech 13.6–15.2.
  At 1 % carried, oak changes by −0.01 to +0.24 points. Both rates are guesses. With rooks too (10 % of acorns by rooks, 9 % by jays), the high rate gives oak another
  0.39–0.79 points. The run ends before we know whether the new oaks replace themselves ([same runs](../experiments/oak_edge.yaml)).
- **Move:** building ([runs](../experiments/oak_first.yaml), three seeds, no deer or disease). On `boxes` oak falls to 0.5–1 stems over 7 cm
  a hectare by year 600, with beech or without. **Entry loses it:** that number is 62–73 % of oak's shortfall behind ash and beech, light at the
  door most of the rest. No seedling dies waiting, by rule, and from 1.3 m to 7 cm oak does as well as ash and beech in the Lakes, 2–3 times worse in the lowland.
- **Gaps do not bring it back.** Felling 1 % of the ground a year removes oak in every wood tried, at the low end, the middle and the high end of the young. Who fills them turns on that end
  ([runs](../experiments/gaps_low.yaml)): beech at the low (73–85 % of trunk at year 600), ash at the high (96–97 %). At 0.065 oak lasts longer
  (4–10 stems) and still falls. In the lowland wood, the only one tried, it holds at 58 % of trunk with 0.065, gaps, and the other kinds at the middle of their counts, and with no two of the three.
- **The two young ends grow different woods** ([runs](../experiments/one_ruler.yaml), three seeds). At year 600 beech leads at the low end (53–58 % of
  trunk) and ash at the high (59–75 %). With every kind at one ruler's middle ash has 38–53 % and beech 22–35 %. Oak is lost at all three, and entry holds
  62–82 % of its shortfall. In 10 km boxes of pine and birch the middle stands within 4 points of the high end.
- **At every number tried up to 0.017 oak falls, beside beech at 0.3** ([runs](../experiments/oak_counted.yaml), three seeds): with ash at 0.11 or 0.06, gaps
  or none, it loses over half its trunk between years 300 and 600 in both woods. To keep even 5 % at 600 it needs about 0.009–0.017 without gaps, and with
  them 0.026 in the lowland and 0.087 in the Lakes.
- **Truth or weald's fault is open.** The marks, set first: under 0.006 the failure stands as counted, over 0.02 it is weald's fault. The counts no longer settle
  it. Those of 0.001–0.002 are from standing woods, with shade in them, so they are no level for a number the light door then cuts. What is left is the
  French storm gaps: 0.006, or 0.017 on Labbra's steps, under or between the marks.
- **Beech does not decide it** ([runs](../experiments/oak_swedish.yaml), three seeds). With oak, ash and beech by one Swedish inventory's ratios (oak 0.010, ash
  0.11), oak falls in both woods, gaps or none, and beech at 0.6, 2.2 or 5 times oak moves its share by 0.6 points at most. Ash leads.
- **Mostly it is the dark floor** ([runs](../experiments/oak_like_for_like.yaml), three seeds; the Swedish count set beside young passing 1.3 m in weald's own woods).
  To give Sweden's flow oak's number must be 0.07–0.12 at weald's 3–4 % floor light. At 10–14 % it is 0.004–0.007 if the light is even, and 0.020 in the one
  wood run that is so light. The French gaps give 0.006, or 0.017; the preset's high end was 0.0028 and is now 0.015. So darkness is most of it, and the number may still be 2–7 times low.
- **One thinning lights the floor for 10 to 20 years** ([runs](../experiments/dark_floor.yaml), three seeds, no gales): 30 % of trunk taken by lot at year 120 takes the mixed wood from 5.3 to
  12.7 %; half the gain is gone in 11 years, by fewer deaths first, then more leaf on the same trees.
- **Less trunk, held, does not** ([runs](../experiments/hold_trunk.yaml), three seeds, `building`): at 37 m²/ha from year 200, by even cuts over kinds and sizes, the floor before each cut is 4.0 % in
  Lakes and 4.4 in the lowland, 4.0 and 4.3 left alone. Leaf lost over 15 m comes back at 5–15 m, and stand leaf does not move. Nor is the floor plainly too dark: the French oak rule gives
  about 5 % at 37 m²/ha and 120 years.
- **A tree gains leaf only by gaining trunk** (same runs): after a cut measured in Italy, begun at its own 33.5 m²/ha, beech grows trunk x 1.22 in ten years (measured 1.25) and leaf x 1.18 (1.43),
  so the roof stays open. One plot. Beech's leaf by thickness is within 15 % of an Austrian line at 40–60 cm and a third over at 20.
- **Pure oak makes its trunk too early** ([runs](../experiments/oak_pace.yaml), three seeds, `building`): 46 m²/ha at 42 years where oak left alone in Slovakia has 30, and 42–52 grown by year 20,
  the dead put back, where Booklet 34's best class gives 23; past about 40 years it grows no faster than that class. Its thickness lead was mostly the bench's planting: 0.61 of it
  at 25 years goes with 10,000 planted for 5,000. One oak in full light gains 20 mm of trunk a year by year 5 (Huber's peak); the best open oaks measured gain 10.
  That 2 cm is the best single year of the fastest 1 core in 100 (Huber 2019 pp. 135–136). [Halved](../experiments/young_pace.yaml), oak has 38 m²/ha at 42 years but 0.74 of class 8's top height at 60, for
  height follows trunk; beech still fills to 50 m²/ha, with 1.4–1.6 times the stems of Slovak beech as thick (1.5–1.9 at the full 2 cm).
  Given [two paces](../experiments/two_paces.yaml), height from the yield tables and trunk at White's open rings, oak holds 36 m²/ha at 42 and 57 years, but beech still 47 at 37 (measured 29), and the Finnish pines
  gain 7.3 m²/ha for 9.5. Beech of 18 cm at 50 years is 11 m tall, 16 with two paces, 21–22 measured. Leaf does not hold beech at 50 m²/ha. Slow deaths (4.9 % a year, of stopped trees only) hold up
  part: by sums the growing trees alone have 36 m²/ha at 37 years, and a faster death would leave too few stems. 83 % of weald's crowded stems have stopped growing; in Slovak oak at most 23–31 % can have.
  [In old mixed woods](../experiments/stopped_trees.yaml) it is the other way: 6 % of beech thinner than their stand's mean have stopped, against 39 % in the 25 building reserves, and the leading trees are too slow.
  Light enters growth under a square root with a dead stop, so beech has nothing at 5 % light and 30 % of full growth at 7 %: a cliff where real trees fade.
  By sums, light without the root suits beech (26 % stopped) and pine and breaks ash (45 % for 6). The leading beech and pines are held back by the stand's wood limit, and ash and oak by it and shade together,
  not by dry years ([sums](../experiments/wood_share.yaml)). To match the reserves, big beech and pines would need a far larger part of the stand's wood.
  A beech's gain rises with its trunk area to the power 0.7 in weald's lowland wood and 1.5 in the reserves ([count](../experiments/ash_stop.yaml)).
  Ten ways were tried by sums on those reserves and none passed. Young ash in deep shade die too seldom: 4 to 13 % in three years at 5 % light, where a fitted model has 40.
- **With ash dieback** oak (at 0.037) still falls in three woods of four, and holds in the lowland with gaps, at 53 % of trunk.
- **How far each end is from Sweden's count:** the middle stands nearest over the three kinds, but ash alone picks the high end, beech the low, and oak none.
  [In a lighter wood](../experiments/oak_light_ends.yaml) (gaps and dieback) the middle gives ash 0.94 and beech 1.03 of Sweden's count by the crown, but its floor is
  at 7.7 %, under the 8 % set for a verdict, so it gave none. Oak is gone by year 600 at every end.
- **In 10 km boxes over 600 years** ([runs](../experiments/preset_middle_bog.yaml), no people or deer) oak is under 0.3 % at every end at the Fylde and in the Lakes. At the old oak number (0.002 at the middle) it has at Wicken
  3–4 % of trunk at the middle and 1–3 % at the ends, most per hectare on the drier ground, where pine still leads. It holds on by old trees: 11–13 stems a hectare there at year 300 and 10–15 at 600 (middle, three seeds),
  while the mean trunk thickens from about 33 to 54–64 cm. **It rests on a loan** ([runs](../experiments/wicken_oak_loan.yaml), three seeds): with birch, ash, elm and eight more kinds on oak's
  drought slope in place of beech's, oak there falls from 3.7 m²/ha to under 0.01. [By kind](../experiments/dry_loan.yaml): ash and elm alone take 77 % of it, after year 200, by overtopping; birch alone 42 % on three seeds, by closing the ground in the first fifty years, but 7 % on a fourth (1 January 2027): how much birch takes is not settled.
- **What fills the floor** (one seed): leaf under 5 m is an eighth to a fifth of the leaf overhead. Thinned from 43 to 33 m²/ha, the leaf over 15 m goes and the leaf at
  5–15 m grows by nearly as much.
- **Oak's own number, from counts alone** ([counts, rule and runs](../experiments/oak_number.yaml)): 0.0016, 0.0046 and 0.015 at low, middle and high, from Labbra and the French
  storm gaps. France's 0.017 above used steps for a 40-year wood on gaps of 20; on the right ones it is 0.0076. With Halliku's one oak the middle is 0.0032; on the other
  kinds' own woods it stays 0.002. The preset is not moved. At all three oak falls in both woods, gaps or none, dieback or none (72 runs). The dark floor comes first: the light
  door passes 3–6 % of oak's young without gaps, against 13–16 % of ash's and beech's. Dieback gives oak under 3 points.
- **Settle:** oaks newly past a fixed size beside the oak trunk standing, from plots measured twice (asked for, swarm #67); young oaks a year in gaps of known age with the oak crown round them mapped, fenced and not, and ash in the same gaps; the floor light of a standing
  wood where young and grown oak and ash are both counted.
- **Before today's rules:** oak held 1–2 % of basal area without beech, `oak_measured` did not lift it, and palimpsest's Lakes runs went
  from 10 to 25 % oak when stems under 5 m were spared.

## GAP 14. Crown sizes
- **Unclear:** the library's adult crown areas are about half the measured ones for beech, and low for elm, aspen, ash and rowan (Pretzsch 2014; Tallo, Jucker et al. 2022).
- **Matters:** shade cast per stem and seed per tree.
- **Settle:** bench `crowns_measured` (on branch `feat/crowns-measured`).
- **Move:** not yet measured.

## GAP 15. Wet-place results rest on wrong flood days
- **Unclear:** the wet-place benches since 23 December used flood days from each square's own runoff, which gives none in half the years in the driest squares.
  wold's ground of today has one number instead, 2.2 days on every floodplain in every year, and no limit acts at it (GAP 4).
- **Matters:** fen and floodplain shares and water depths, the wet limits and alder.
- **Settle:** how long floodplain soil stays wet, by month; then rerun the depth sweeps and the wet places. Flood days by river
  (an option to come in wold) are unlikely to reach a limit.
- **Move:** unknown; comparisons between arms may stand.

## GAP 16. Sitka spruce: timber wrong
- **Unclear:** g1's one peak sets height and diameter pace together; fitted to Booklet 48's height (peak 1.05 cm/yr), Sitka grows half the trunk area (52 against at least 65 m2/ha at 60 yr), while pine, beech and oak at Huber's 2.0 grow too much.
- **Matters:** any planted-conifer run.
- **Settle:** height and diameter with paces of their own: a change of form, not another fit.
- **Move:** Sitka's stems and trunk area; labelled unthinned, own seed untested.

Tried (height_growth split, off): height on Booklet 48's top-height curve and diameter at Huber's peak by height group, each at its own pace. Sitka at 2,500 a ha, 8 C / 1,400 mm, 3 seeds: trunk area 52 m2/ha at 20 yr (table 24), stems 550 at 60 (table 1,209), top height 14 at 40 (table 17.2; the curve times R lags the table, light budget or not). Pine and oak grow MORE wood young under split (total at 20 yr 75 v 47, 60 v 45), beech the same: the excess is Huber's diameter peak itself, not the coupling.

## GAP 17. Closed woods hold too much trunk
- **Unclear:** why pine, as single trees under the `boxes` preset, from bare on Rannoch-like ground, reaches 60–63 m²/ha at 100 years. Birch reached 42–49 at 80 years until 2 January 2027; on its measured leaf, now in the preset, it holds 26–28. The marks are 46 and 31: Booklet 34's poorest main crop and half again, the half a guess.
- **Matters:** shade under closed woods, and which kinds hold them.
- **Settle:** for pine, an unthinned stand table that builds and judges nothing (none is open), check which sizes die and how much the survivors grow (below). Birch is mended by its leaf: measured, it is twice what weald gave it at 20 cm of trunk. The same source's oak and pine rows do not fit, and light measured under each kind agrees ("Birch's measured leaf alone", below). First get measured leaf area of closed pine and birch stands ("Leaf that falls under shade", below).
- **Against measured, unmanaged stands:** on Hülsmann et al.'s 20 build plots (`experiments/reserve_boxes.yaml`, `building`), `boxes` holds 6 to 10 % too much beech at 300–500 years, at the median of eight reserves. With 0.3 m of soil in place of 1 m and a wider yearly temperature swing the excess falls to 0–1 % at the low lowland end. The one plot of pine alone (Pfynwald, dry) holds 51 m²/ha against 29 measured, and 59 at 100 years; neither thinner soil nor a wider yearly swing removes that. So the excess shows for pine, at one place, and hardly for beech.
- **Move:** see below; all `building`, 3 seeds unless said, `bench_box/closed_deaths.py`.
- **Leaf through the crown, designed and not built** (31 December 2026, `building`). weald holds a tree's whole leaf in the 1 m layer at its
  top, and reads its light there. Hanging leaf through a depth of crown raises trunk, because spread leaf evens the light and more
  trees live. In a toy stand that repeats weald's 62 m²/ha of pine, depth with a redrawn growth curve and shedding gave 71–84, and
  birch 55 → 98–139, three seeds. Trunk left without leaf was only 0.5–1 of it. This agrees with the leaf-depth row below.
  - `Model._slope` reads height for thickness from the light at the top layer, so any change to leaf depth moves the shape of trees
    too: 13 of pine's 22 extra m²/ha in the toy.
  - Growth stops at 8 % light at the tree's **top** (`light_response_94`, light-demanders). The 8–11 % measured for grown birch is
    the light at its **lowest** living leaf (Wiesner 1907), so the two are not the same limit.
  - Measured crown depths exist for whoever returns to this: living crown over height about 0.28–0.39 in pine, overtopped to
    leading, 0.42–0.57 in oak and 0.48–0.61 in beech; birch 0.4–0.6, down to 0.25 in the most crowded (Hasenauer & Monserud 1996, Ilomäki 2003,
    Johansson 1996, via librarian crown-depth-1.md).
- **Crowded crowns losing shaded leaf, height spared, girth by Pressler: a second toy, outside weald, fails** (1 January 2027, `building`, [runs](../experiments/toy_stand.yaml)).
  Against Finnish pines and oaks at eight spacings, crowns came out far too shallow (oak 0.20 and 0.25 of height for 0.51 and 0.72, with oak leaf at 0.75 to 1.5 m² a m³ of crown, known from one tree). With crowns so wrong it says nothing for or against
  leaf loss in real trees. Crowded oaks came out thin with every step off, but the stems were fed, and equal trunk a hectare alone makes them 48 % thinner (measured: 38).
- **Upkeep charged by leaf and height, leaf left at the top: tried in the same toy, not built** (31 December 2026, `building`). Pine's measured
  costs bring it to 48 m²/ha (39–56) and the floor to 0.21 of open light, but growth stops at 60 years: 0.59, 0.11 and 0.01 m²/ha a year at
  40–60, 60–80 and 80–100 against the book's 1.04, 0.73 and 0.40. Birch comes to 40–69 and oak to 18–42, their costs unknown.
  **Settle:** new fine root a year per leaf held, pine, within 25 %, three closed stands; the whole carbon account of one closed stand
  each of oak and birch, each part within 20 %; and light curves of grown oak leaves, sun and shade.

The first row is the preset up to `boxes@1cf1b502`; the others are changes to it. Oak and beech use the low end for young trees only. The last four rows are single-seed looks outside `closed_deaths.py`. The corresponding settings include `GB_SCALE=1.0`, adding `growth_table` with `growth_mean=0` for the next row, and `height_growth=split` or `top_height` for the last. The exact commands were not preserved. None is adopted.

| Changed | Pine at 100 yr | Birch at 80 yr | Why not |
|---|---|---|---|
| nothing | 60–63 | 42–49 | |
| pine's crowns half as wide again (low end) | 60–62 | | cover goes 1.0 → 1.5 and trunk area does not move: shade comes from leaf by trunk, not from crowns |
| deaths by growth (`growth_table`, ten-year mean) | 54–55 | 30 low end, 34–35 high | oak at 200 yr 34–39 → 22–26 (mark 30–41); beech at 100 yr 44–46 → 56–57 (mark 47); in the mixed high end two kinds are left at 300 yr, of three to five |
| the same, falling with trunk size | 52–55 | 27–28 low end, 31 high | birch passes at the low end and sits on its mark at the high; oak 27–31, beech and mixing fail as above |
| deaths by growth and size as counted (`growth_size`) | 52–54 | 26 low end, 28 high | oak at 200 yr 21–26, beech at 100 yr 57–58, two kinds left at the high end; pine's floor keeps 3–6 % of light |
| leaf by trunk as measured (`leaf_stem`, Forrester 2017) | 64–65 | 25–28 | birch passes at both ends, beech is untouched and three to five kinds stay mixed; but oak falls to 11–15 at 200 yr, and pine rises |
| birch's measured leaf alone (`leaf_stem="forrester2017_birch"`) | 60–63 | 26–28 | birch passes at both ends and no bench is harmed: **in the preset since 2 January 2027** |
| a stop at the light of the lowest living leaf (`light_foot="high"`) | 46–48 | 42 low end, 47 high | halves pine's stems, where unmanaged pine has more than weald; pine and ash go from plots they lead |
| light use as its sources give it (1.0, not 1.4; 1 seed) | 52 | 42 | grows the Finnish pines too slowly |
| the same, with deaths by growth of the year (1 seed) | 44 | 29 | passes both marks for the wrong reason: the Finnish pines reach 30 m²/ha, measured 37 |
| leaf spread down a third or half of the tree (1 seed) | 67–74 | 44–45 | more trunk: the overtopped live longer |
| height with a pace of its own (`split`, `top_height`; 1 seed) | 59–63 | 0–51 | no less pine; `split` loses birch |

Three measured pine plots (Saarinen et al. 2022; `bench_box/finn_control.py`), 13 years from 1,336 stems and 27.6 m²/ha:

| | Stems a ha | m²/ha | Trunk area dying a year |
|---|---|---|---|
| measured | 1,249 | 37.1 | not told |
| preset | 1,320–1,324 | 36.3–36.5 | 0.02–0.04 |
| with deaths by growth | 1,200–1,217 | 34.0–34.3 | 0.18–0.20 |
| Nordic inventories' rule (Siipilehto et al. 2020) at the measured stand | | | 0.10 |

So growth in trunk area is about right, too few trees die under the preset, and too many under the table. Weald's pines there grow 1.4 m taller in the time, the real ones 5.5 m: not explained. Across the controls the mean gain was (37.1 − 27.6) / 13 = 0.73 m²/ha a year. Their crown cover (0.62–0.99 by outline, `tools/finn_crowns.py`) therefore gives no ceiling. [Saarinen et al., Fig. 2 and accompanying text](https://doi.org/10.3389/fpls.2022.817792) report no thinning of the controls since establishment of the trials in 2005–06. An earlier thinning took place in the early 1990s ([later evidence](../experiments/light_given.yaml)).

The Nordic estimates of 0.10 above and 0.2–0.3 m²/ha a year for pine at 46–62 m²/ha were worked out by hand. The substitution into the published equations was not recorded and weald did not run this rule. Those estimates alone cannot tell whether it would hold pine at 46.

**Intermediate deaths, building** ([paired runs](../experiments/finn_scale.yaml)). The simulated stand starts at 27.1 m²/ha against 27.6 measured. Compare gains over 13 years. The preset gains 9.2–9.4 against 9.5 measured. At three quarters of the table hazard the stand loses 85–103 stems/ha against a measured net loss of 87, but gains only 7.5–7.9 m²/ha. Against the preset on the same seeds that is 76–90 fewer stems and 1.5–1.8 m²/ha less trunk. Even half strength widens the gap in trunk gain. Before fitting deaths to stem counts, check which sizes die and how much the survivors grow.

**Which pines die, building** ([paired trees](../experiments/finn_survivors.yaml)). At three quarters of the table hazard, the extra trees lost started at 13.6–14.0 cm mean diameter against 15.5 cm for those surviving both runs. Under the preset those lost trees would have held 1.63–1.83 m²/ha at the end. The common survivors gained only 0.09–0.10 more under the table. At fixed growth, taking the smallest final trees to reach each table count costs 0.39–0.50 m²/ha against the preset, which already falls short.

**When the smallest die, building** ([paired runs](../experiments/finn_release.yaml)). At the measured net loss of 87 stems/ha on every seed, taking the smallest preset survivors costs 0.40, 0.37 and 0.37 m²/ha. That leaves gains of 8.89–9.04 against 9.5 measured. With whole trees (87.11 lost per ha), moving those extra deaths from the end to the start gives the remaining trees less than 0.001 m²/ha extra over thirteen years on each seed. This uses hindsight to pick trees in one synthetic stand. The model puts each tree’s leaf in the layer at its top, so removing shorter trees below that layer may free little light for taller survivors.

**Losing larger neighbours, building** ([paired runs](../experiments/finn_neighbours.yaml)). Moving losses from year thirteen to the start recovers about 0.20 m²/ha for pines near the median final diameter and 1.69–1.75 for the largest. That repays only 11% and 34–35% of their respective costs. On seed 1 the early cuts also lose another 0.44 and 1.33 stems/ha. Against removing the smallest early, the stand gains 1.15–1.23 less with the middle cut and 2.81–2.99 less with the largest. None brings the gain closer to 9.5 than the preset's own 9.3–9.4 (unrounded 9.26–9.44 here; 9.2–9.4 in the shaded-leaf table below, where the end areas are rounded before the gain is taken). These are three choices made with hindsight in the same model stand. They cannot tell which trees died in Finland. The 87 is a net loss, so real deaths were higher if any stems grew in; the bench has no entry to show that.

**Leaf that falls under shade, building** ([paired runs](../experiments/shaded_shares.yaml), superseding [the first record](../experiments/shaded_leaf.yaml)). Didion et al. 2009 (`didion2009gaining`) let the leaf on a trunk of given thickness fall as the leaf above it grows, and cut growth with it (`canopy="forclim2009"`). Both arms use that leaf to cast shade. The first record shared the stand's caught light (`light_budget`) by the **1994 leaf**, so an overtopped tree that had shed leaf still claimed light by its old leaf; neither of its arms tested the shaded leaf throughout. `light_budget` now takes the canopy's leaf and the model passes the 2009 leaf at its ga1, while every other canopy keeps the 1994 leaf: a test holds the 1994 budget unchanged and the overtopped share down, and every preset row below equals the first record's, seed for seed. Switching the cut off (`shaded_leaf`, `A_CLGF` at 1e9) also removes the crown-length factor beside the leaf ratio in the cut, so in the mixture it removes more than leaf lost.

Trunk area in m²/ha over three paired seeds. Oak and beech use only the low end for young trees.

| | Pine, 100 yr (at most 46) | Birch, 80 yr (at most 31) | Oak, 200 yr (30–41), from thick young trees | Beech, 100 yr (at most 47) | Finnish pines, gain in 13 yr (9.5) | Kinds left at 300 yr |
|---|---|---|---|---|---|---|
| preset | 60–63 | 42–49 | 35–39 | 44–46 | 9.2–9.4 | 3–5 |
| `shaded`, growth cut | 31–36 | 15–19 | 22–24 | 27–29 | 3.3–3.4 | 1–2 |
| `shaded_leaf`, cut off | 32–37 | 19–24 | 23–24 | 27–29 | 3.4–3.5 | 3–4 |

Both arms pass pine, birch and beech by overshooting below their marks, and both fail oak and the Finnish pines. For pine, oak planted thick as saplings, beech and Finnish trunk gain, the change in leaf alone accounts for most of the effect. Beside `shaded`, switching the cut off adds only 0.5–1.2 m²/ha of pine, 0.4–1.0 of oak, 0.1 of Finnish gain and 0.1–0.3 of beech on paired seeds, though 2.1–6.5 of birch. Birch barely moved from the hybrid rows (0.1 or less); the hybrid's near-mark pine (45–49), beech over its mark at 49 and Finnish gain (7.3–7.4) were artifacts of the wrong shares. In Finland both arms leave 1,060–1,076 stems/ha against 1,249 measured, with 0.24–0.25 m²/ha a year dying against 0.02–0.04 under the preset (`dead_ba_yr` in the paired runs). That stem loss is not new for `shaded`, which already left 1,066–1,079 under the old shares; only `shaded_leaf` fell, from 1,308–1,316, so the light budget's sharing by the shaded leaf is the likely cause of the added deaths for that arm alone. Deaths by cause were not recorded, so the record does not show that they were slow-growth deaths. `shaded` leaves 1–2 kinds mixed; `shaded_leaf` leaves 3–4, but alder holds 80–82% of crowns at the high end, against a leader of at most 51% under the preset. Oak planted at one height still explodes without the cut (60–70 m²/ha; 21–24 with it): on seed 1 its first-year leaf area was 2.78 against 6.66 in the preset (first record, under the old shares; not re-read under the corrected shares). Neither arm is adopted, and no default changed: `forclim2009` stays off outside these arms.

**Leaf and trunk area, one seed.** Across the preset, the measured leaf (`leaf_stem`, first record's readouts) and `shaded_leaf` with corrected shares (`leaf_held` in the [paired runs](../experiments/shaded_shares.yaml)), pine and birch from bare ground and oak from thick young stands end on seed 1 with 4.25–6.22 m² of leaf (one side) per m² of ground. Trunk area ranges from 13.5 to 65.3 m²/ha. This suggests checking how much leaf a closed stand holds and how much each trunk carries against measurements.

**Crowding should make trees slender, and weald's do not feel it, building** (`shape` in [light use](../experiments/light_use.yaml)). In the Finnish trials, control pines gained 1.67 m of height for each cm of thickness in 13 years, moderately thinned ones 1.15–1.27 and heavily thinned ones 0.66–0.82. Height gain itself hardly differed. weald's control bench gives 0.56. The 1.67 may be too big, since all seven treatments climbed at twice their class's pace; that crowding makes trees slender rests on the treatments side by side. So Booklet 34, a thinned table, cannot judge the shape of an unthinned stand. This is a fault of its own: it hides that Finland's stand makes a third too little wood, and does not explain Rannoch's trunk. Trunk is twice the wood over the height (form 0.5), and weald's Rannoch pine already keeps class 6's height; at 1.7 m a cm it would hold about 45 m²/ha with a mean tree 26 m tall, where that class tops out at 20.8 m.

**Poor soil has not been tested.** The run on poor ground behind "poor soil changes nothing" changed nothing because pine and birch both score 1.0 on `poor` in `SOIL_FOOD`. Very poor ground (0.71 for pine) takes pine only from 62 to 58 (one seed), since a site factor cuts what a tree asks for, and crowded pine is already held below that by its light.

**The birch lead is weaker than it looked.** Forrester et al. (2017) report stand trunk areas of 7.7–21.3 m²/ha, mean 15.5, and mean diameter 8.5 cm for the combined birch row (*B. pendula or B. pubescens*, [Table 2, PDF page 57](https://air.unimi.it/retrieve/dfa8b99a-f8da-748b-e053-3a05fe0a3a96/FORECO_2017_103_Revision%201_V0.pdf#page=57)). We use the birch leaf equation up to 28 m²/ha. The table describes the species data as a whole and gives no separate range for that equation. The same paper reports that leaf at a given thickness generally falls as stand trunk area rises. The line in the code has no such term, so birch may pass its mark by carrying too much leaf. The paper's Table A.5 has since arrived (31 December 2026) and holds no such row for birch, oak or beech, only for pine and alder: this lead ends here for birch.

**Pine's leaf by stand trunk area, building** ([runs](../experiments/pine_leaf_stand.yaml), `leaf_stem="forrester2017_stand"`, off by default). Table A.5's eq. 4 cuts a pine's leaf by 5 % for each m²/ha its stand holds. By hand, an even-sized stand of 20 cm pines then carries 2.3 m² of leaf a m² at 20 m²/ha and 0.8 at 60, where the preset carries 2.2 and 6.5. The paper's own eq. 6, with stem number in place of trunk area, gives 4.8 for that same stand at 60, and its pine stands held 16 to 37.6 m²/ha: at 40 to 60, eq. 4 is a guess. In the runs pine stops at 35–37 m²/ha, but only because a crowd of young pines fills every tree slot. With three times the slots it falls to 27 at 100 years and 15 at 150, under 50,000 small stems a hectare. The Finnish pines gain 7.6–7.8 against 9.5, and pine leaves the mixed wood. Held at 30 or 40 m²/ha beyond that point, eq. 4 leaves pine at 63 and 69 (one seed). Not adopted.

**Pine's leaf by stem count, building** ([paired runs](../experiments/pine_leaf_density.yaml)). In Table A.5's equation 6, doubling stems per hectare gives a pine of fixed diameter 13 % more leaf. Counting all live stems, even small ones, brought trunk area at 100 years down by 7.0–8.2 m²/ha at the low end and 11.9–12.5 at the high end. More stems stood overall but fewer reached 7 cm. All six runs exceeded the mark of 46, with 48.9–53.8 m²/ha. The high end filled some patches, so we doubled the tree slots there. That moved trunk area by at most 0.2 m²/ha. Finnish wood gain fell from 101–102 to 85–87 m³/ha against 156 measured. The option stays off.

**Grown trees stopped at the light of their kind's lowest living leaf, building** ([runs](../experiments/light_foot.yaml), `light_foot`, off by default). If pine keeps no leaf under 22 % of open light, a pine whose top is darker than that should fail. The stop brings pine at 100 years from 60–63 to 46–48 m²/ha on six runs of six. It is the wrong cure. Finland's pines gain 7.1–7.2 m²/ha for 9.5 measured and 9.2–9.4 under the preset. At Pfynwald 2, pine alone and unmanaged, 1,369 stems a hectare of 16.4 cm were measured. The preset has 968–1,077 of 26–27 cm, and the stop leaves 509–635 of 29–33. In the three plots pine leads beside other kinds, its share of trunk at the high end falls from 83–94 % to 10–19 %. Pine's figure is one stand on one day; at 15.5 % pine holds 53–56, and at black pine's 9 % nothing moves. So weald's closed pine has too few stems and too thick, not too many: look at the girth each pine puts on, not at more deaths.

**Birch's measured leaf alone, building** (same runs). Light measured under each kind says which row of Forrester's table to take. As −ln(light) over trunk area, birch has 0.07–0.17 in Sweden against 0.075–0.107 in weald at 40 and 60 years, in the low half, which leaves room for more leaf. Pine has 0.05–0.09 against weald's 0.048, already too little, so the row that cuts its leaf goes the wrong way. Oak's 0.063–0.099 against about 0.065 asks for a little more leaf and not the row's 1.7 times at 20 cm. With birch's row alone, birch holds 25.7–28.1 m²/ha at 80 years on six runs of six (mark 31, preset 42.6–49.3). Three to six kinds stay in the mixture (preset four to six), and the medians of the reserves' beech plots move by at most 0.5 m²/ha. Halving birch's borrowed light use instead left it at 44 (one seed, high end). 

**The preset takes it, building** (2 January 2027, [runs](../experiments/birch_leaf.yaml), `boxes@ec07d919`; the lines to meet were written first, and all five were met). Closed birch holds 25.7–28.1 m²/ha at 80 years on nine runs of nine. On dry Highland ground at 400 years pine goes from 61–66 % of trunk to 71–75 %, where the 17 open pinewoods have 71 to 78; those were chosen for pine, so they judge weakly. By 1,000 years dry Highland pine is under 1 % with either leaf (birch holds the ground at 22–23 m²/ha for 44–47). On deep bog pine gains 4–9 points at 400 years and birch's share falls by a quarter to a half; no open count says what bog should hold. Twelve kinds mixed keep five or six at 300 years. Not foreseen: on moist lowland ground pine falls faster after year 200, at index 0.98 from 15–29 % to 3–18 at 400 years, mostly to ash. `leaf_stem="off"` puts the old leaf back. **Settle:** wold's own boxes at Rannoch, Breckland and Wicken with the new preset.

**How much do the smallest pines count, building** ([paired runs](../experiments/pine_small_stems.yaml)). Counting a 3.5 cm stem as a quarter of a 7 cm stem in equation 6 gave the wood less leaf. We counted by trunk area up to 7 cm and in full above it. That threshold comes from our stand check and is an assumption. At 100 years, 219–250 more stems a hectare reached 7 cm than when every stem counted in full. Trunk area rose by 4.5–4.8 m²/ha at the low end and 6.5–7.2 at the high end, to 55.4–58.6 across both ends against the mark of 46. Finnish wood gain stayed at 85–87 m³/ha to the nearest cubic metre, against 156 measured.

**Why the thickness-only cut raised pine.** Stand leaf still rises with trunk under that line, so a full stand catches about 97 % of the light it caught before (floor light 0.050 → 0.079), while the overtopped get half as much light again: 1,530–1,600 stems over 7 cm stand at 100 years against 1,164–1,184. The table gives needles' projected area. Half the whole skin, which weald's double-sided leaf may mean for pine, is about 1.5 times larger; on that reading weald's pine line already lies within a fifth of the table's at 10–30 cm and needs no cut. Which one ForClim's pine leaf means has not been checked.

**Light use at 1.0 and the wood account, building** ([light use](../experiments/light_use.yaml), `experiments/wood_sum.py`). At its sources' 1.0 in place of 1.4, pine holds 51–52 m²/ha at 100 years on six runs of six, but it is 2 m shorter, so the mark for its height falls too, to about 48. Birch stays at 42 and 48–49, a fault of its own. Oak (33–36), beech (38–40) and the mixture (four to six kinds) pass. The Finnish pines gain 6.7–6.8 against 9.5. Their height ends 3.7 m short even at five times the source's light use, because height follows thickness: about 0.6 m a cm there, against 1.7 measured. The fit that chose 1.4 used 56.5 for pine only as a ceiling (`bench_box/die_fit.py`: `loss = max(0.0, np.log(max(BA, 1e-3) / 56.5)) ** 2`), and pine stood at 27–28 in it, so pine did not push it up. That fit had deaths by growth on and older entry; `boxes` has neither.

The source's 0.35 g a MJ comes from thinned Swedish stands of 57 years and 17.8 m, on light cut for cold months. weald takes it for a tree of no height, cuts it by height, and does not cut the light for cold (about 0.76 of the year's light would be left at Rannoch, [by hand](../experiments/cold_cut.py)). The two slips roughly cancel near 17 m at 1.4. Against Booklet 34's class 6 the closed pine stand makes 1.3, 1.2 and 1.8 times the wood at 50, 70 and 90 years. About 1.24 of that is its fuller canopy, by weald's own leaf line on the book's stems. What is left is growth after about 75 years that does not slow as the book's does.

**Every number as its source gives it, building** ([light given](../experiments/light_given.yaml)). Light use 0.35 at 57 years, falling with age, light cut for cold, and each place's own sunshine, with nothing fitted: it fails on both benches. The Finnish pines make 95–97 m³/ha of stem in 13 years against 156. Their trunk gain, 8.6–8.8 against 9.5, hides this, because weald puts too much wood into girth. Judge that bench on wood. Rannoch pine holds 51–53 m²/ha at 100 years, near the mark for its 20.5 m, but makes 1.3, 1.3 and 2.1 times class 6's trunk a year at 40–60, 60–80 and 80–100. So too much growth is being offset by some other fault, and this is not a near pass. By hand, on weald's leaf line, class 6 makes 0.44, 0.40 and 0.23 g a MJ caught at 50, 70 and 90 years.

The cold cut was wrong twice before this result stood. It first used 38 °C for the rule's top and 24-hour means, where the source has 40 °C and day-time means (0.71 of the light left at Rannoch, now 0.76). Then Finland's months were a guess (0.72, now 0.74 on CHELSA's highs and lows).

Finland's control plots make 0.55 g a MJ, 1.6 times the source, [by hand](../experiments/finn_thinned.py). Leaf does not explain it: the source's own leaf line gives the same light caught. Nor does thinning: moderately thinned plots, which catch what the source's stands caught, make 0.50–0.56. Ground explains little. On [Gustavsen's 1980 curve](../experiments/finn_site.py) for south Finnish pine the trials reach 25 m at 100 years by their top height at the start and 26 m by their mean height at the end, and the source's own rule for ground then gives 1.02 to 1.18 times. At Rannoch (20.8 m) that rule gives 0.27–0.31 at 50 years and 0.24–0.28 at 70, further below the book.

**How sure Finland is.** Finland fails on wood, by about 40 % as measured. The trees climbed at twice their class's pace (5.2 m against 2.5–2.6) for a reason nobody has found; at class pace the shortfall would be about 15 %, and light use 0.39 g a MJ. The 1.6 hangs on that climb too: do not set light use from it. It is not a measuring error at the end, where clinometer and laser agree (21.4 and 21.3 m); how the start was measured is not stated. Rannoch's failure does not lean on this. **Settle:** what drove the climb: the trials' heights by year, to 0.5 m.

**Three cautions on this bench.** The trials ran 13, 12 and 12 years, not 13 (mean 12.3), so every gain weald shows there is about 5 % too kind: 8.6–8.8 m²/ha is 8.2–8.3 and the preset's 9.2–9.4 is 8.7–8.9, against 9.5. The controls lost about 30 % of their stems to a thinning in the early 1990s and may still have been answering it. Their deaths are soft, 87 stems/ha by one paper and 24 by another: the runs above on which pines die and when had the loss of 87 imposed or judged against it, but no default was set from it. Fit nothing to it.

**Open question: does pine's light use fall with age, and how fast?** The source's fall is slow, 0.5 % a year, across stands of many ages. A steeper one would fit the book, but only the book asks for it, so it is not tried. **Settle:** stem wood and light caught in one unthinned pine stand as it ages from 40 to 100 years, or in stands of several ages on like ground, to 15 %.

**Deaths by growth and size, building** ([runs](../experiments/growth_size.yaml), `growth_size`, off by default). The build reserves' deaths, counted by growth in three steps of thickness, with nothing fitted, sink by the rule set beforehand on all three seeds: oak, beech and the high-end mixture all fail, and Finland's wood falls to 74–76 m³/ha of 156. Taking the counts' low or high end, or filling thin cells another way, sinks too. On today's code the older slope by size (`GROWTH_DEATH_SIZE` 1) leaves oak 27–31 and beech 57–58, so counting adds nothing to it: the counts kill big oaks growing 0.2–0.5 cm a year twice as fast as the slope. Beech gains trunk because slow beech die at 3–4 % a year by the counts and 4.9 % by ForClim's rule. No gale fells a tree in 150 years on the oak or pine bench, so gales are not counted twice there. Birch passes, but mostly on the older table's numbers: only 5 of its 18 cells have counts from three reserves.

**Overtopped oaks nearly stop, building** ([split](../experiments/growth_spread.yaml), `experiments/oak_growth.py`). Set beside the 25 build reserves by thickness over the stand's mean tree, weald's leading oaks over 30 cm grow as measured: at 100 and 150 years 0–6 % of them grow under 0.1 cm a year, against about 4–5 % where the reserves were read to the millimetre (7–9 % with the coarse readings, as first written). Of those thinner than the mean, 87 % and 59 % do, against 27 %, coarse readings in it; over all sizes, read to the millimetre, 18 % of oaks at 0.75–1 of the mean do. That is a lead and not proof: the reserves have 89 such oaks, two thirds in one reserve. Shade slows them, 9–11 % of light at their tops; the stand's wood limit adds a little. They stand on in deep shade with their leaf, as overtopped pines do. **Settle:** yearly growth and light at the top of overtopped oaks in closed one-age stands, 100 trees or more in at least five woods.

**More deaths do not open the canopy.** Light at the floor, `boxes` then `growth_size`: pine at 100 years 5 % then 6 % (low end); the mixture at 300 years 6 % then 6 % (low end) and 3 % then 3 % (high end). Measured under pine from 39 years on: 10–22 % of usable light, those stands thinned (closed-wood-light-3.md, librarian).

**Tree slots do not bind.** With 4,608 slots a patch in place of 1,536, the preset and light use 1.0 give the same numbers to 200 years at both ends (one seed). They bind only under equation 4.

The mark of 46 is class 4's, 17.3 m tall at 100 years. weald's pine follows class 6 (20.8 m), where the same sum gives 51. The preset is over that too.

## GAP 18. Pine's long lead in the Highlands

These are building comparisons. The original box runs and the earlier growth experiments used the wind rule before #56.

- **Pine in the Highlands.** At Rannoch and Breadalbane the December runs gave pine 88–96% of trunk area after 400 years without deer. Whether that is too much remains open. The [17 open pinewoods](../experiments/pinewood_shares.yaml) averaged 70.8% in 1971 and 71.5% in 2018–22 from 5 cm diameter. Leaving out Glen Orchy and Ardgour for later commercial spruce gives 77.7% and 77.6% as an exploratory comparison. Across all 17 woods, plots carrying at least 30 m²/ha were 88% and 94% pine respectively. These woods were chosen for pine, browsed and used in building.
- **Dry ground and bog.** With the corrected wind rule (#56), the [16 ha synthetic wood](../experiments/highland_growth.yaml) holds 55–65% pine on dry ground and 81–86% on bog at 400 years across all diameters. The paired difference is 19.5–29.0 points. The old 33–54% dry and 80–89% bog figures used twice the frontal area in the wind calculation. The [earlier comparisons](../experiments/highland_pine.yaml) of seed sources, height and background deaths also predate that fix.
- **Seedling pace.** At full growth in the open, hill birch reaches 1.3 m in 15.4 years on average against pine’s 18.3 with the preset hold. Giving birch alone its lowland pace cuts pine by 8.6–20.4 points on dry ground and 27.0–51.9 on bog. On bog at the low count that leaves pine ahead on every seed (55–59%), reversing the [earlier result](../experiments/highland_birch.yaml) of 26–36%. This measures sensitivity to pace.
- **Wind and entry on bog.** The [corrected wind runs](../experiments/highland_winter.yaml) supersede the large winter effects reported before #56. With the preset seedling growth on bog, halving drag on bare crowns before calculating stand roughness cuts pine by 0–1.4 points at 400 years and 0–4.9 at 1,000. No trees fall to wind in the first 400 years on two of three seeds. Giving birch pine’s entry curve cuts pine more in every pair, by 2.5–4.5 and 4.7–12.0 points respectively. Together they leave 83.5–84.9% pine from 5 cm at year 400. At year 1,000 across all diameters they leave 69.0–70.6% at the low seedling count and 41.9–46.1% at the high count.
- **Growth and entry together.** In the [new runs](../experiments/highland_growth.yaml), using pine’s measured leader growth and fitting young birch’s response relative to pine from the planting trial costs pine 13.2–25.3 points at 400 years against the preset on bog. With this growth rule, shared entry costs another 1.2–4.4 points at 400 and 2.7–20.6 at 1,000. Winter drag alone moves pine by at most 0.4 and 1.4 points respectively. At 1,000 years with both changes pine holds 41–42% at the low count and 18–23% at the high count. Birch takes the rest. This bog does not explain the late rise of rowan in the mapped runs.
- **Where pine keeps half.** In the [synthetic map](../experiments/highland_map.yaml) with water 4–35 cm down, trial-based seedling growth cuts pine by 17.6–19.6 points at 400 years (mean paired change per seed). Changing pine alone at 5 cm adds 2.0–5.6 points. Given pine’s measured curve, the drop comes when young birch also takes its fitted curve. With the original entry rule, high count and both curves, pine leads at 4–10 cm with two birch cells and loses with four. By 1,000 years water depth matters most. At 2 cm there is almost no wood, even where every stem is pine.
- **Birch alone.** [Keeping pine on preset growth](../experiments/highland_birch_only.yaml) and changing only birch below 1.3 m costs pine 25.3–28.3 points at 400 years under the original entry rule (mean per seed across the four depths from 4 to 35 cm). Pine holds over half in 49 of 96 woods against 96 on the preset. By 1,000 years both this change and the paired curves leave pine ahead only at 4–5 cm with the low count and two birch cells.
- **Sown pine alone.** In the [same synthetic woods](../experiments/highland_sown.yaml) with original entry, applying the sown pine curve alone cuts pine majorities at 400 years from 96 to 63, against 49 for changing birch alone. At 5 cm and 400 years pine holds over half only with two birch source cells. By 1,000 years it holds over half in 11 of 12 woods with two birch cells and two of 12 with four, both at high count. At 35 cm pine gains 10.4 points on average against preset growth. The [depth check](../experiments/highland_onset.yaml) shows that this comparison samples only the assumed 20% growth at 2–10 cm and full recovery at 35 cm. Moving the start of recovery from 10 to 17 cm, as fitted on two prepared peat trials, changes none of those inputs.
- **Between the two ends.** With [water 15–30 cm down](../experiments/highland_onset.yaml), changing young birch alone cuts pine majorities from 96 to 24 at 400 years and from 24 to zero at 1,000. Changing young pine alone leaves 84–96 and 38–50 respectively. The choice of pine trial matters most at 15 cm at year 400, where it moves mean pine share from 81% to 46%. Birch still leaves less pine on average at every tested depth and count. One wood reverses the order by 0.33 points at 1,000 years. Rowan has gone by 400 in all these synthetic woods, so they do not explain its late rise at Rannoch.
- **Birch entry on poor peat.** Earlier synthetic bog runs missed the rule that halves birch entry on very poor ground. In the [synthetic woods with peat chemistry](../experiments/highland_peat.yaml) at the former wet growth input of 0.1, that rule adds 7.5–8.6 points to pine’s share at 400 years and 18.3–19.9 at 1,000, averaged over five water depths. Pine holds more than half in 81 of 120 woods at 1,000 years against 37 without the penalty.
- **Growth on wet ground.** Raising the assumed wet growth input from 0.1 to 0.3 adds 6.5–7.8 m²/ha of trunk at 400 years and cuts pine’s share by 38.0–40.5 points at 1,000. At 0.3, removing the birch entry penalty cuts pine by less than the forecast 15–35 points in four of nine comparisons at 5–17 cm after 1,000 years. It still cuts pine more than changing young birch growth alone in all three repeats at 5 cm and in each repeat’s mean over five depths (11.6–14.3 against 8.3–9.9 points). Growth cuts pine more in three of the 15 individual comparisons, at 17 and 25 cm in the second repeat and at 35 cm in the first. At 35 cm with the low seedling count, raising the wet growth input cuts rowan’s share from 44.9% to 9.2%. Removing the entry penalty as well leaves rowan at 1.5%.
- **Survival in wet hollows.** [Planted entry](../experiments/planted_entry.yaml) fits three summers in Swedish depressions but predicts only 43% of dry pine survival at the adjacent hinge against 76% observed. With paired growth at 5 and 7 cm, it cuts pine majorities from 36 to 14 of 48 synthetic woods at 400 years. Keep it for sensitivity only.
- **Young birch before #56.** [Measured seedling growth](../experiments/wet_seedlings.yaml) now stands behind `seedling_wet` for pine. If birch seedlings slow with water as pine's do, pine's share at 400 years moves by under 10 points with water at 7–18 cm. If they do not, as one field trial reads, pine loses 20–54. [Silver birch and pine planted side by side](../experiments/planting_positions.yaml) lean that way in a comparison chosen afterwards. Against the hinge, birch retained about 1.6 times as much of its relative growth in wet hollows as pine did. The marks set beforehand came out undecided, because pine missed its control. A birch curve fitted to that trial (`paired`) costs pine 20–50 points with water at 5–10 cm. Downy birch at measured depths is still wanted.
- **Summer water before #56.** With winter drag and water averaging 5 cm deep, giving birch pine’s May–October window on its own entry curve cuts pine’s share by 13.8–16.5 points at 400 years when July and August water is 1 cm deep. It adds 2.4–7.8 points when it is 9 cm deep. These [paired runs](../experiments/highland_summer.yaml) repeat the same synthetic summer each year (`building`).
- **Growth on bog before #56.** In the [annual counts](../experiments/highland_balance.yaml) at the high end, more birches than pines survive to year 400 on average, yet birch holds only 16% of trunk area. Using the existing water-depth curves after 1.3 m alone cuts pine by 9.7–18.8 points across six pairs. Birch adds more trunk than it loses to extra deaths. Total trunk rises by 12–14 m²/ha on average. These are synthetic stands with water at 5 cm all year (`building`).
- **Late succession.** The earlier dry runs left 1–8% pine at 1,000 years. The [corrected gale runs](../experiments/highland_gales.yaml) leave about 0–1%, with birch ahead and rowan averaging 13% at the low count. Treat the high count as diagnostic. The new annual check found up to 2,066 occupied slots on dry ground by year 400, above the 1,536 available in that comparison. Earlier sensitivity runs linked rowan’s rise to its shade score and light class. The step from score to young deaths is borrowed from other kinds.
- **Settle:** a measured native mixture that weald has not used, best without deer; the wind load on bare birch, for which only two trees of 1955 were found, and its anchorage; measured times to 1.3 m for pine and birch on the same hill ground, especially on bog; measured growth of pine and birch on bog (the guessed wet input, 0.3, enters under a square root; it was 0.1 until the end of 2026, and was [chosen on pinewood counts already seen](../experiments/bog_trees.yaml)); counts of young rowan in shade; and pine's young trees under birch.
- **Move:** pine down with more birch nearby, quicker birch seedlings or a lower pine; up with bog and cold.

## GAP 19. Fitted numbers set with gales on before the Raupach `lam / 2` fix (#56)
- **What changed:** `rates.stand_moment` and `rates._canopy_cap` used `cs + cr * lam` on ForestGALES's doubled frontal area `lam = breadth * depth * CD / spacing**2` instead of `cs + cr * lam / 2` (`fgr`'s `gammasolved_fun.R`, "corrected by SH Sep 2017"), roughly doubling stand wind moments and raising the cap friction ratio $u_*/u_h$ from 0.305 to 0.428.
- **Fitted numbers set with gales on (affected):** Four constants in `src/weald/processes/rates.py` were fitted in `closed-stand-today` (`7873971`, and re-checked on single trees in `closed-stand-single`, `cba302c`), where `bench_box/die_fit.py` ran `disturbance="storm"` (default `storm_rule="gales"`, wold's Breckland storms, 3 draws) against the 25 building reserves and unthinned pine 56.5 (`grow_fit.py` on felled Booklet 34 had no gales):
  - `rates.GB_SCALE = 1.4` (fitted at range top `[0.6, 1.4]`)
  - `rates.GB_FALL = 0.9` (fitted in `[0.0, 1.2]`)
  - `rates.GROWTH_DEATH_SCALE = 1.0` (kept as counted; the fit's best was `0.5`)
  - `rates.GROWTH_DEATH_SIZE = 0.0` (fitted in `[0.0, 1.2]`)
  All four carry this note in `src/weald/provenance/records.yaml` and `paper/tables/`. The rejected `bench_box/jfit` runs also used the doubled form. The old `gales` rule failed the 1987 stand-height check in `checks/c4_5b_felling.py` with a mean error of 19.2 points of area against a mark of 13.9 (`9c95b9e`). The old rule fitted no parameter to this check. The later optional pulse fits PULSE_PERIOD to these pine stands and Carron spruce (experiments/storm_pulse.yaml). See the rerun below. Lothar remains shut.
- **Fitted numbers NOT set with gales on (unaffected):** `rates.STORM_LIFT_H50` (9.55) and `rates.STORM_LIFT_SIGMA` (0.345, Carron 1968 least squares, `storm_rule="lift"` only), `lime.tw_seed` (16.5 °C, Pigott fertile-year ramp), `sitka.h_max` (60 m) and `sitka.kg_peak_obs` (1.05 cm/yr, `bench_box/sitka_fit.py` runs `disturbance="none"`), `rates.SEEDLING_WET["birch_paired"]` (0.34 at 0 m, curve fit in `experiments/planting_positions.py` with no stand run), `rates.DROUGHT_LINE_SETS` (tree-ring fits), `rates.TOP_HEIGHT_*`, `rates.CROWN_ASH_HEMERY`, `rates.K_LIGHT`, `rates.YOUNG_K_LOW`, `rates.PHI_POLY`, and `browse.*`.
- **Settle:** Refit `closed-stand-today` (`GB_SCALE`, `GB_FALL`, `GROWTH_DEATH_SCALE`, `GROWTH_DEATH_SIZE`) under the corrected `lam / 2` gales if `growth_table` or `light_budget` calibration is reopened. Keep Lothar shut.

### 30 December 2026, building (#89)

**Do not infer storm losses from the boxes preset.** With shelter and corrected
frontal area, the default misses the 1987 mark of 13.9 points by 29.4 points.
The opt-in `changes={"storm_rule": "gales_interior"}` also misses it.
Run `uv run python checks/c4_5b_felling.py` at dd206d2 for the stand checks
alone. These are deterministic comparisons of stem fall probability with
area blown, using the card's stand dimensions and winds.

| 1987 pine, mean absolute error in points | 41/1.8 | 45/1.7 | 51/1.6 |
|---|---:|---:|---:|
| Same observed mean for every class | 26.1 | 26.1 | 26.1 |
| gales | 43.5 | 43.3 | 38.0 |
| gales_interior | 34.0 | 22.2 | 24.0 |

| Top height (m) | Area blown (%) | gales (%) | gales_interior (%) |
|---:|---:|---:|---:|
| 5.9 | 9.9 | 0.0 | 0.0 |
| 9.8 | 22.6 | 0.0 | 0.0 |
| 13.3 | 28.8 | 0.0 | 21.1 |
| 16.3 | 34.6 | 0.6 | 49.5 |
| 18.9 | 71.0 | 0.4 | 43.9 |
| 20.9 | 94.3 | 0.5 | 43.2 |

Removing shelter alone gives 43.1 points at the middle wind. Instead, hold
shelter, wind height, gust conversion and anchorage fixed and replace only
the ForestGALES 2.5 equation 6 base term with
[fgr's interior ratio](https://github.com/tom-locatelli/fgr/blob/0636e245/R/edge_gap_gust_factor.R)
at nine heights, with no gap. For the tallest class the peak load rises
from 2.62 to 4.81 times the mean. This explains much of the low fall
probability but still gives the wrong slope above 16 m.

Carron spruce at 38 m/s mean, sheltered, from 5.25 to 11.25 m in 1.5 m
steps, gives 0, 0, 37.7, 46.2, 66.6% by default and 0, 0.2, 98.1, 99.4,
99.9% with the interior factor. Both clear the height step. The latter
greatly exceeds the 37–70% area blown across soils in the upper three classes.

The stand check omits the open crown limit and shared storm draw in boxes.
In `test_interior_gust_reaches_box_stems` the same 45 m/s gust on planted
15 m pines felled 0, 0, 0 stems by default and 0, 80, 0 with the interior
factor (paired seeds 1–3). This checks that the setting reaches trees.
It cannot establish long-run losses or revise earlier Highland shares.


### 31 December 2026, building (#119): why `gales` fells almost nothing

Sums by hand on weald's own formulas. The 1987 stand heights and Carron are spent: they build here and prove nothing.

- **On the pine and oak benches the preset's woods have, in effect, no gales.** `gales` needs a gust of about 61 m/s to fell 1 pine in 100 on the pine bench,
  20 m tall. The strongest there in 150 years are 43–53; 1987 was about 45. No tree fell on either.
  The six 10 km boxes are the same ([count](../experiments/gales_boxes.yaml), one seed, 200 years): gales make under 0.1 % of late deaths in each. Rannoch,
  the windiest, loses 5 stems a hectare of 3,012 in a century, though its highest ground once met 69 m/s. What weald has said from these boxes was
  said without gales.
- **The fault is the peak**, the largest turning moment over the mean. `gales` uses 2.6, ForestGALES's term for a tree at the
  forest's edge, on the mean load of a tree inside, which is about four times smaller. The tunnel measured 4.0–8.3 inside
  (Gardiner 1997), about 6 at the 1987 stands' spacing; `gales_interior` gives 4.8.
- **`gales_interior` is no mend by itself.** It comes near 1987's middle classes only because two missing steps partly cancel:
  the wind is not carried from the station to the wood (0.59 over one pine wood, measured), and the tunnel's peak is for 30 seconds or
  10 minutes, not an hour (1.28 or 1.08 times more by theory, which its authors think low).
- **With every number measured and none fitted, almost nothing falls** ([sum](../experiments/gale_numbers.yaml)). Pine loses 0–5 % in every
  1987 class at the middle wind, Carron 0–1 % at the 29–31 m/s measured near it. The load falls short 1.5–3.1 times for pine and 1.9–2.5 for
  the spruce that fell. The measured gust over a wood, twice the hourly mean, gives the same peak within a tenth.
- **What could make up the twofold:** roots that start to give at 0.72 of the final pull (Latvian pine), trees by edges and gaps, at 2.2–2.3
  times the inside peak, and soaked ground. None is in the rule. weald may also hold tall pine a quarter too firmly: Finnish and Latvian pulling
  tests give 70–73 kNm where Nicoll's slope gives 94.
- **Losses by height are not explained.** From 13 to 21 m load over anchorage would have to rise 1.87 times, and the classes share one
  spacing for their height. Gusts that differed by district, 41 to 51 m/s, could give up to 1.55: planting years by district would test it.
  Falling trees that open their neighbours steepen losses but do not order them by height.
- **Shelter is wrong for whole stands.** `shelter` uses the wind inside a canopy for a stand beside one. In the 1987 check
  it leaves the 5.9 and 9.8 m classes no wind; they lost 10 and 23 %.
- **Carron cannot be tuned to.** Nobody measured its wind. The computed hourly mean of 79 knots was 1.4 times the measured one at Leuchars in the same hour; stations near Carron read 56–60 knots, 29–31 m/s, for weald's 38.
- **`gales_pulse` counts sway twice:** the tunnel's model trees bent and swayed (swarm #56), and its 3.6 s was fitted on both storms.
- **Settle:** (1) the largest moment in an hour on trees inside a wood, in gales, over its mean, within 20 %; (2) how a pine's hold falls
  under many pulls short of failure, and on soaked soil, within 20 %; (3) how much of the 1987 and Carron woods stood within a tree height of an
  edge; (4) pulling tests on British pine over 18 m, 30 trees on three sites or more; (5) 1987's planting years by district. Until then no rule
  is built, and the peak and the carried wind go in together, never one alone.

### 2 January 2027, building. A falling tree exposes the next

An optional rule counts sway once and reaches 13.62 points of pine error
against 13.9 for the height rule. It uses the Finnish pine pulling equation
and assumes repeated loading finishes a pine at first root damage. Both storms
helped set how often the first tree stands exposed and how often a fall
exposes the next. The three taller Carron classes lose 37, 51 and 67 %,
within the two soil readings in each class ([runs](../experiments/gale_shared.yaml), `gales_edge`).

The fit depends on the wind. At the lower and upper winds pine error reaches
23.46 and 25.60 points. Even at the middle wind, 16.3 m pine loses 63 %
against 35 % seen. At the assumed Carron wind of 38 m/s the tallest spruce
loses 67 %, at 30 m/s only 25 %. On the hectare bench the present spread
passes all 18 trunk area marks against 17 for the former spread. The sole
miss is 0.12 m²/ha over the upper limit for oak. Pine has only a ceiling.
Keep the rule for exploration. Lothar stays shut.

## GAP 20. An opening gets full light whatever stands round it
- **Unclear:** a stand sees only its own leaf (section 8.4), so an emptied 900 m² stand has full light at the ground beside
  trees of any height.
- **Matters:** what comes up where a storm or a death opens a stand, and any claim that a kind returns once gaps open.
- **Move:** building ([rays round one opening](../experiments/gap_light.yaml)). In a 30 m opening in 20 m trees the ground gets
  0.35 of open light, 0.29–0.51 with all inputs but tree height pushed one way or the other; 0.58 with 10 m trees and 0.21
  with 30 m. Nine tenths needs an opening about 16 tree heights wide, 10 ha. Laid over the twelve-kind bench for three paired
  seeds, this light cuts crown cover at year 50 from 121–122 to 57–58 % and pine from 23–24 to 12–13 % of crowns. Oak's
  cover does not rise.
- **Limit:** that test rings **every** stand with 20 m walls for a century and does not give the lost light to the trees
  round it. It bounds what one opening does; it is not a forecast for a wood. Among stands of equal height side shade
  should do nothing.
- **Measured:** two openings, seen after the forecast. Suserup's light along its north–south line agrees in shape (r 0.66–0.74).
  Madingley's tree height is not recorded. `GAP_LIGHT` (0.2) is sky light alone there; all light was about 0.15.
- **Move:** `side_light="swap"`, off ([record](../experiments/side_shade.yaml), building). Stands swap light layer by layer with
  those of the eight cells round theirs, so no wall height is needed and light is kept. Of weald's own floors, 144 of 144 and
  188 of 192 fall within 0.05 of rays. It moves closed woods too: at year 100 from a closed start, crown cover 103–112 to
  126–132 %, pine 18–21 to 14–15 % of crowns, holly, hazel and rowan up. No default without refitting how kinds mix.
- **Settle:** light measured over whole openings of known width and tree height, and under woods of mixed height; how far canopy
  height differs inside a hectare against between hectares, after storms.

## GAP 21. Birch's drought slope is borrowed, as are ash's and elm's, and they decide the dry east
- **Unclear:** how much a dry year slows birch. Nobody has counted it over enough places: birch has rings from four, where 20
  with 40 years each are wanted (wold `experiments/drought_birch.yaml`). On evaporation by the sun weald lends it beech's slope, 2.68, the steepest
  counted. Oak's, 1.23, is the better guess by a rule set beforehand; birch's own three dry places lean to beech's.
- **Matters:** any share of any tree in the dry east. Give both slopes, as two ends; neither stands alone.
- **Move:** building ([runs](../experiments/birch_slope.yaml), [again on later code](../experiments/dry_east.yaml); table by `experiments/dry_east.py`). Per cent of trunk
  area, birch on beech's slope then on oak's, 10 km boxes from bare ground, no people or deer, mean of three seeds:

| Box | Young trees | Pine, 50 years | Birch, 50 years | Pine, 200 years | Birch, 200 years |
|---|---|---:|---:|---:|---:|
| Breckland | low end | 63 / 37 | 24 / 55 | 73 / 47 | 16 / 45 |
| Breckland | high end | 71 / 37 | 24 / 60 | 86 / 58 | 7 / 37 |
| Wicken | low end | 49 / 34 | 30 / 50 | 62 / 42 | 14 / 37 |
| Wicken | high end | 53 / 33 | 25 / 50 | 71 / 52 | 8 / 28 |

- **What stands:** pine holds the most trunk at 200 years on both slopes, on every seed; at Breckland's low end by only 1 to 3
  points on oak's. **What does not:** that pine leads from the start (on oak's slope birch leads at 50 years in every
  run, and at the low end the two are level at 100), and that evaporation by the sun moves the dry east from birch to pine (with the older lent slope, 1.87, it does not).
- **These boxes have birch's old leaf.** With its measured leaf ([runs](../experiments/birch_leaf.yaml), a stand-in for the boxes' slopes, in the preset since 2 January 2027) birch on oak's slope holds 26–40 % of trunk at 200 years
  for 33–48, and the wood 40–50 m²/ha for 61–65. Pine's lead grows by 11 to 17 points. On beech's slope little moves. So the lent slope still decides the dry east, by less.
- **By year 600 it decides the whole wood** ([runs](../experiments/wicken_oak_loan.yaml), Wicken, middle, three seeds). With birch, ash, elm and the other kinds without a count moved from
  beech's slope to oak's, the box goes from pine 27 %, beech 27, ash 14 and elm 4 to pine 1, beech 9, ash 43 and elm 16. Ash's and elm's slopes are as uncounted as birch's.
  [Breckland goes the same way](../experiments/dry_loan.yaml): pine 24 %, beech 46, ash 19, elm 6 become pine 1, beech 15, ash 58, elm 21. **Ash and elm do it:** moved alone they give nearly the same woods in both boxes. Birch alone moves pine's share to birch.
- **Ash or elm, not known:** they were only moved together. Ash ends with two to three times elm's trunk, but that is who holds the ground, not who took it: either alone might do most of it. Both diseases are off in
  these runs, elm disease and ash dieback, so neither wood is one of today.
- **How it is told:** any dry wood past year 200 is given at both ends, ash and elm on beech's slope and on oak's.
- **What is known of the two:** in one German study ash kept 0.89 of its growth in dry years and oak beside it 0.92; white elm by two Bavarian rivers kept 0.92, oak 0.76, beech 0.79. So beech's slope looks
  too steep for both, on thin evidence. Ash's own could not be counted (wold `experiments/drought_ash.yaml`): of two ring places one is not dry, and the other is a Berlin park, perhaps watered, where
  ash's slope goes with oak's and not with beech's. A hint, no more.
- **What rests on it past year 200:** Wicken and Breckland in the boxes, and GAP 13's lowland wood (index 0.90) in every run there: `oak_first`, `one_ruler`, `oak_counted`, `oak_swedish`, `oak_light_ends`,
  `oak_like_for_like`, `oak_number`, `gaps_low`, `hold_trunk`, `dark_floor`, and `ash_waiting`, `disease`, `elm_suckers`. The Lakes bench (index 1.0) and Rannoch's wet ground do not.
- **No judge:** nothing open counts trees in either box.
- **Settle:** rings from 20 dry, open, unwatered places or more, 40 years each: ash first, then elm, then birch.

## GAP 22. Growth on wet floodplain rests on a figure chosen on bog

31 December 2026, building ([runs](../experiments/fylde_moved.yaml)).

- **What happened.** Pine's and birch's growth with water at 0.1–0.3 m was raised for bogs, from 0.32 to 0.55 of their best (0.1 and 0.3 inside
  the square root). It holds on any ground. On the Fylde's floodplain pine went from 11 to 31 m²/ha and alder from 30 to 19; at Carlisle pine
  from 18 to 28 and alder from 23 to 15. One seed, low young end.
- **What the figure rests on.** Pinewood counts on Rannoch's deep peat, already seen. No trial of growth on floodplain chose it.
- **What is counted.** First-year birch 0.41 by weight with water at 14 cm over 45, alder beside it 0.66 (McVean 1956). Old pine on fed peat
  0.36–0.67 at 10 cm. That leans to the lower figure on floodplain, weakly. Alder gets 0.85 in weald.
- **Settled by choice, 1 January 2027:** the preset keeps 0.3 to bog (base status 0.12 or less) and takes 0.1 elsewhere. The 0.1 is a guess too; the evidence above leans to it weakly.
- **What it moves** ([runs](../experiments/preset_middle_bog.yaml), one seed, year 200): on the Fylde's floodplain pine −20 m²/ha at the low end and −30 at the high, alder +11 and +16; in the box pine
  −10 and −13 points of trunk, alder +10 and +13. In the Lakes' wet valley floor and floodplain pine −5 to −10, no kind of the box by over 0.4 points. Wicken under 1.1 points.
  Bog stays within 0.4 m²/ha and dry slopes within 0.2. By year 600 they drift by up to 1.6 and 1.8, about as far as seeds differ. Only seed and wind shelter
  link them to the wet ground in the model; how much each gives is not shown.
- **Left as they are:** alder gets 0.85 for 0.66 counted by weight, so weald may favour it on wet ground. The curve under the square root, used where no guess stands, has shares of growth in it and should have been squared.
- **Settle:** growth of pine, birch and alder side by side on wet mineral soil with the water measured, over five years or more, within 0.1 of
  best growth; or open counts of the three on undrained floodplain with its water known.

## Where code and documents disagree

| Where | Document says | Code does |
|---|---|---|
| `rates.py` comment on `H0` | "ForClim's 1.27 cm dbh at breast height" | a recruit at $H_0$ gets 0.5 cm (GAP 6) |
