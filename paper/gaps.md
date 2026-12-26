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

## GAP 3. Tracked water with the ForClim index has no spin-up year
- **Unclear:** with `water: tracked` and no `aet_pet_tm` from the ground, weald runs the bucket for one year from full.
  SyntheticGround and TileGround spin up from the previous year.
- **Matters:** the same site gets a wetter index under tracked water.
- **Settle:** pass the previous year into the tracked path.
- **Move:** unknown. No reported run uses this path.

## GAP 4. Flood harm is a straight line with no source
- **Unclear:** the hazard is 0.3 × min(1, flood days / 60) × (1 − wl_tol), and the establishment cut is the same. No
  flood-duration mortality rule was found for these taxa.
- **Matters:** this, with wold's class values, decides riparian woodland. In a wold trial on Newark's bank, basal area
  went from 56 m²/ha at 0 flood days to 18 at 12 (a 100-year wold trial on the bank at Newark).
- **Settle:**
  - a lethal-duration table by taxon. The Environment Agency 2009 flood-storage report, Table 4.1, gives 20–150 days by
    wood type; its own source is secondhand.
  - the agreed threshold sensitivity: no harm below 20 days.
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
- **Unclear:** a wold test checks that the ForClim one-layer buckets agree. Nothing checks the 0.3 m top layer, the 0.4 open-ground demand or Thornthwaite PET between weald and wold.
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

## GAP 13. Oak does not regenerate
- **Unclear:** oak stays at 1–2 % of basal area in the cell even without beech, and measured light, acorn and jay values do not lift it (`oak_measured`).
- **Matters:** oak is the commonest British broadleaf.
- **Settle:** palimpsest's storm arms show sparing the middle storey is half of the gap; the rest is unexplained.
- **Move:** oak 10 → 25 % in palimpsest's Lakes runs when stems under 5 m are spared.

## GAP 14. Crown sizes
- **Unclear:** the library's adult crown areas are about half the measured ones for beech, and low for elm, aspen, ash and rowan (Pretzsch 2014; Tallo, Jucker et al. 2022).
- **Matters:** shade cast per stem and seed per tree.
- **Settle:** bench `crowns_measured` (on branch `feat/crowns-measured`).
- **Move:** not yet measured.

## GAP 15. Wet-place results rest on wrong flood days
- **Unclear:** the wet-place benches since 23 December used flood days from each square's own runoff, which gives none in half the years in the driest squares.
- **Matters:** fen and floodplain shares and water depths, the wet limits and alder.
- **Settle:** wold's river-based flood days, now being benched; then rerun the depth sweeps and the wet places.
- **Move:** unknown; comparisons between arms may stand.

## GAP 16. Sitka spruce: timber wrong
- **Unclear:** g1's one peak sets height and diameter pace together; fitted to Booklet 48's height (peak 1.05 cm/yr), Sitka grows half the trunk area (52 against at least 65 m2/ha at 60 yr), while pine, beech and oak at Huber's 2.0 grow too much.
- **Matters:** any planted-conifer run.
- **Settle:** height and diameter with paces of their own: a change of form, not another fit.
- **Move:** Sitka's stems and trunk area; labelled unthinned, own seed untested.

Tried (height_growth split, off): height on Booklet 48's top-height curve and diameter at Huber's peak by height group, each at its own pace. Sitka at 2,500 a ha, 8 C / 1,400 mm, 3 seeds: trunk area 52 m2/ha at 20 yr (table 24), stems 550 at 60 (table 1,209), top height 14 at 40 (table 17.2; the curve times R lags the table, light budget or not). Pine and oak grow MORE wood young under split (total at 20 yr 75 v 47, 60 v 45), beech the same: the excess is Huber's diameter peak itself, not the coupling.

## Where code and documents disagree

| Where | Document says | Code does |
|---|---|---|
| `rates.py` comment on `H0` | "ForClim's 1.27 cm dbh at breast height" | a recruit at $H_0$ gets 0.5 cm (GAP 6) |
