# Gaps in the weald methods draft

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
  1.5 m. The bench records a "deep-soil fault of the ForClim bucket" (commit 221b75e).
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
  went from 56 m²/ha at 0 flood days to 18 at 12 (wold-v0, mail, 22 Dec; bank height since corrected).
- **Settle:**
  - a lethal-duration table by taxon. The Environment Agency 2009 flood-storage report, Table 4.1, gives 20–150 days by
    wood type; read by wold, and secondhand to its source.
  - the agreed threshold sensitivity: no harm below 20 days.
- **Move:** on the Humber bank, 0.04–1.6 m²/ha with flood hazard against more without it (report `weald-tiles.md`, old
  store).

## GAP 5. Height is the state, and diameter stops at 0.9 of h_max
- **Unclear:** weald grows height and derives diameter. To keep the inverse finite, diameter is frozen past
  $X_{max}$ = 0.9 (assumed, range 0.85–0.95). ForClim grows diameter.
- **Matters:**
  - 76–81% of equilibrium basal area sits in capped trees (`tools/probe_cap.py`);
  - big trees cannot thicken, which the Scottish pinewoods needed;
  - capped trees are judged for slow growth on $R$ alone;
  - `ALLOM_S` and `X_MAX` are 3rd and 5th in the prior ranking, moving basal area by up to 199 and 17 m²/ha.
- **Settle:** a diameter state with an increment that declines with size (ForClim's, or a fitted curve such as Adams et
  al. 2009), tested against the pinewoods set-aside or Bunce data. This is a decision for Fergus.
- **Move:** removing the cliff alone moves mesic basal area from 60.2 to 175.4 m²/ha. A proper diameter model could move
  every closed-forest result.

## GAP 6. Every live tree gets 0.5 cm of diameter added
- **Unclear:** `rates.dbh` adds 0.5 cm for any $h > 0$. The record for $H_0$ says ForClim's recruits enter at 1.27 cm.
- **Matters:** small trees' basal area and crowns, so shading by saplings.
- **Settle:** find where the 0.5 came from in landsim, or set it to ForClim's value with a source.
- **Move:** unknown. Small at stand level: a 0.5 cm stem has 0.2 cm² of basal area.

## GAP 7. ForClim's slow-growth mortality, 0.368: hazard or probability?
- **Unclear:** weald uses 0.368 as a yearly hazard, giving a 0.308 chance of death. If ForClim's `kSlowGrP` is a
  yearly probability, weald's stress mortality is about 16% lower.
- **Matters:** how fast suppressed trees die, and so stand density and self-thinning.
- **Settle:** read Huber 2019 ch. 3 p. 141, or Bugmann 1996 p. 2059, for how the value is applied.
- **Move:** unknown. The bench's mesic run under `ForClim stress only` gave 63.8 m²/ha against 63.6 default, but that
  variant changes the rule, not the constant.

## GAP 8. A stand-replacing reset on a 200 m² stand
- **Unclear:** the 300-year reset (Huber's shifting mosaic) clears a whole stand. On 200 m² pinewood plots, 15% of
  plots are cleared over 50 years.
- **Matters:** stand size changes what the reset means, and patch size was not part of Huber's calibration as weald
  uses it.
- **Settle:** an interval per area, or a partial disturbance.
- **Move:** unknown for the pinewoods. The bench's disturbance-interval variants (100–1000 years, none) move mesic
  basal area. Not tabulated here.

## GAP 9. Two self-thinning cases fit no slope
- **Unclear:** bins with `slow_growth_forclim` report no slope, for beech and for birch.
- **Matters:** self-thinning is a pattern weald is judged by, and the default rule is the one that fails.
- **Settle:** look at the stand trajectories in that suite.
- **Move:** none on other results; a hole in verification.

## Where code and documents disagree

| Where | Document says | Code does |
|---|---|---|
| README | `uv run pytest` takes about 50 s | the full suite took 18 min 28 s on battery, efficiency cores, at weald 7acaf2c |
| `provenance/records.yaml` header | statuses published, adapted, prior | six statuses: measured, published, adapted, fitted, assumed, borrowed (`provenance.STATUSES`) |
| record `ground.pet` | PET = 6.5 × max(T, 0) | SyntheticGround's default is Thornthwaite (`pet="thornthwaite"`); the degree rule is the `pet="degree"` option |
| `rates.py` comment on `H0` | "ForClim's 1.27 cm dbh at breast height" | a recruit at $H_0$ gets 0.5 cm (GAP 6) |
| wold class values | riverbank 40 flood days, scour 0.03 (old stores) | new stores: 2 days, 0.003; results name their store |
