# Data in weald: origins, licences, credits

A new data file needs a line here: `tests/test_data_listed.py` fails without one.

weald's code is under Apache-2.0 (`LICENSE`). The data below are not: each keeps its own licence, given here. Where a licence asks for a credit, the credit is the line in quotes.

## checks/data/

| file | from | licence | credit |
|---|---|---|---|
| `bk34_main_crop.csv` | Hamilton, G. J. & Christie, J. M. (1971) *Forest Management Tables (Metric)*. Forestry Commission Booklet 34. HMSO, London. Tables 58 and 70-72, four species groups. | Open Government Licence v3.0 | "Crown Copyright, courtesy Forestry Commission (1971), licensed under the Open Government Licence." https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/ |
| `carron1968.csv`, `carron1968_stands.csv` | Holtam, B. W. (ed.) (1971) *Windblow of Scottish Forests in January 1968*. Forestry Commission Bulletin 45. HMSO, Edinburgh. Tables 1 and 10, Carron Valley. | Open Government Licence v3.0 | "Crown Copyright, courtesy Forestry Commission (1971), licensed under the Open Government Licence." |
| `storm1987_parkland.csv`, `storm1987_pine.csv`, `storm1987_pine_stands.csv` | Grayson, A. J. (ed.) (1989) *The 1987 Storm: Impacts and Responses*. Forestry Commission Bulletin 87. HMSO, London. | Open Government Licence v3.0 | "Crown Copyright, courtesy Forestry Commission (1989), licensed under the Open Government Licence." |
| `odbl/hulsmann2018_plots.csv`, `odbl/hulsmann2018_parts.csv` | Summaries by plot and reserve, worked out by weald from Hülsmann, L., Bugmann, H., Cailleret, M., Brang, P. & Meyer, P. (2017) *Calibration data for empirical mortality models of 18 European tree species*. EnviDat, https://doi.org/10.16904/envidat.27. `tools/hulsmann_plots.py` rebuilds them. | **ODbL 1.0** (contents: DbCL 1.0). Not Apache-2.0. See `odbl/LICENSE`. | "Contains information from *Calibration data for empirical mortality models of 18 European tree species* (Hülsmann et al., EnviDat, https://doi.org/10.16904/envidat.27), which is made available here under the Open Database License (ODbL) v1.0, https://opendatacommons.org/licenses/odbl/1-0/." Also cite Hülsmann et al. 2018, *Ecological Applications* 28:522-540, https://doi.org/10.1002/eap.1668. |

## tools/

| file | from | licence | credit |
|---|---|---|---|
| `tools/pinewoods/` | Bunce, Shaw & Wood (2015), https://doi.org/10.5285/56a48373-771c-4d4a-8b5a-45ef496c6e55 ; Smart, Wood, Seaton et al. (2023), https://doi.org/10.5285/5e268e86-4a4f-4112-bf2d-c3b0179c915c | Open Government Licence v3.0 | "Contains data supplied by UK Centre for Ecology & Hydrology." © UK Centre for Ecology & Hydrology |
| `tools/swiss/climate.csv` | MeteoSwiss climate normals on a 1 km grid; heights from swisstopo DHM25 / 200 m | CC BY 4.0 (MeteoSwiss); swisstopo terms of use for free geodata | "Source: MeteoSwiss"; "©swisstopo" |
| `tools/humber_squares.csv` | Means over eight 10 km squares of wold's natural store of Britain, as it was on 22 December 2026. Sources below. | Open Government Licence v3.0; HydroLAKES CC BY 4.0; CHELSA CC0 1.0 | below |

**Sources of `humber_squares.csv`.** That store was not on the machine this was written on, so these are read from wold's code of that day (what a natural cut of Britain takes in), not from the store's own list:

- **Height and habitats** (OS Terrain 50), **water** (OS VectorMap District, OS Open Rivers, OS Open Names): "Contains OS data © Crown copyright and database right 2026. Contains Royal Mail data © Royal Mail copyright and database right 2026. Contains National Statistics data © Crown copyright and database right 2026."
- **Lakes** (HydroLAKES v1.0): Messager, M. L. et al. 2016, *Nature Communications* 7:13603. CC BY 4.0.
- **Geology** (BGS Geology 625k): "Contains British Geological Survey materials © UKRI 2026."
- **Climate** (HadUK-Grid v1.3.0.ceda, 1981-2010): Met Office; Hollis, D. et al. 2019, *Geoscience Data Journal* 6:151-159. "Contains public sector information licensed under the Open Government Licence v3.0."
- **Climate where HadUK-Grid has none** (CHELSA v2.1): Karger, D. N. et al. 2017, *Scientific Data* 4:170122; https://doi.org/10.16904/envidat.228.

## bench_box/

| file | from | licence | credit |
|---|---|---|---|
| `bench_box/jfit/classes.json`, `bench_box/jfit/gyc.json` | Top heights and basal areas by age in Forestry Commission Booklet 34, as `bk34_main_crop.csv`, and fits to them | Open Government Licence v3.0 | as `bk34_main_crop.csv` |

## weald's own, under Apache-2.0

- **Lake District peat.** `experiments/lake_peat.jsonl` holds simulated ground and tree summaries from `experiments/lake_district_sun.py --grow-peat` (weald `fae4fa9`, wold `db83385`). Each of three profiles ran for 200 years with seeds 1–3. See `experiments/lake_peat.yaml` for the ground inputs and command.

- **Trees on water by the sun.** `experiments/sun_boxes.jsonl` holds 66 simulated ground and tree summaries from `experiments/sun_boxes.py` (wold `5f2bc41`), five boxes by warmth and by the sun, seeds 1–3, and Rannoch on grown peat. `experiments/sun_boxes_lent.jsonl` holds six more with the lent drought slope held. No observations. See `experiments/sun_boxes.yaml` for inputs and commands.
- **Trees on mapped bog.** `experiments/bog_trees.jsonl` holds 42 simulated ground and tree summaries from `experiments/sun_boxes.py --bog-water` (wold `181a984`), Rannoch and the Lakes, seeds 1–3. No observations. See `experiments/bog_trees.yaml`.
- **The same with weald's other guess.** `experiments/bog_trees_guess.jsonl` holds 12 more, with `--wet-guess 0.3`. No observations. See `experiments/bog_trees.yaml`.
- **Birch on oak's drought slope.** `experiments/birch_slope.jsonl` holds 18 simulated tree summaries from `experiments/sun_boxes.py --birch 1.23` (wold `ec6bbcb`), Breckland, Wicken and Rannoch, seeds 1–3. No observations. See `experiments/birch_slope.yaml`.
- **The dry east again.** `experiments/dry_east.jsonl` holds 14 simulated tree summaries from `experiments/sun_boxes.py` on boxes@76e451bf (wold `f0fc203`), Breckland and Wicken, birch on both drought slopes. No observations. See `experiments/dry_east.yaml`.
- **Gales in the boxes.** `experiments/gales_boxes.jsonl` holds 8 simulated counts of gusts met and stems felled from `experiments/gales_boxes.py` on boxes@76e451bf (wold `f0fc203`). No observations. See `experiments/gales_boxes.yaml`.
- **What moved the Fylde.** `experiments/fylde_moved.jsonl` holds 11 simulated tree summaries from `experiments/sun_boxes.py` on wold `f0fc203`, the Fylde, Carlisle and Rannoch, growth on wet ground three ways. No observations. See `experiments/fylde_moved.yaml`.
- **Oak's young number in the preset.** `experiments/oak_preset.jsonl` holds 78 simulated tree summaries from `experiments/sun_boxes.py` (wold `f0fc203`) and `experiments/oak_first.py`, with oak's old number and its new one. No observations. See `experiments/oak_preset.yaml`.
- **One ruler for young trees.** `experiments/one_ruler.jsonl` holds 8 simulated tree summaries from `experiments/sun_boxes.py` (wold `f0fc203`), and `experiments/one_ruler_bench.jsonl` 18 from `experiments/oak_first.py`. No observations. See `experiments/one_ruler.yaml`.
- **Gaps at three ends of the young.** `experiments/gaps_low.jsonl` holds 15 simulated tree summaries from `experiments/oak_first.py`. No observations. See `experiments/gaps_low.yaml`.
- **The preset before and after 1 January 2027.** `experiments/preset_middle_bog.jsonl` holds 21 simulated tree summaries from `experiments/sun_boxes.py` (wold `f0fc203`), Wicken, the Fylde and the Lakes to year 600. No observations. See `experiments/preset_middle_bog.yaml`.
- **The new preset in the dry east and the cold north.** `experiments/preset_middle_bog_2.jsonl` holds 14 simulated tree summaries from `experiments/sun_boxes.py` (wold `f0fc203`): Breckland, Rannoch, and Wicken with light at the floor and with lent drought slopes on oak's. No observations. See `experiments/preset_middle_bog_2.yaml` and `experiments/wicken_oak_loan.yaml`.
- **The lent drought slope in the dry boxes.** `experiments/dry_loan.jsonl` holds 21 simulated tree summaries from `experiments/sun_boxes.py` (wold `f0fc203`): Breckland and Wicken, three seeds, with no kind, all eleven, birch, or ash and elm moved to oak's slope. No observations. See `experiments/dry_loan.yaml`.
- **Breckland evaporation.** `experiments/breckland_sun.jsonl` holds 18 simulated ground and tree summaries from `experiments/lake_district_sun.py --site breckland` (weald `ff5bb46`, wold `7ce75db`). Three profiles ran for 200 years at both young ends with seeds 1–3. `experiments/breckland_capped.jsonl` preserves the nine original high runs excluded after seed 2 filled all 3,072 slots. See `experiments/breckland_sun.md` for inputs and commands.
- **Birch's measured leaf in the preset.** `experiments/birch_leaf.jsonl` holds 258 simulated tree summaries from `experiments/birch_leaf.py` at `bf0932a` (seeds 1–3, low, middle and high young ends, birch on its old and measured leaf): dry-east stand-in slopes and floodplains, Highland dry ground and deep bog (water at 5 and 17 cm, and at 17 cm with the planting trial's seedlings), closed birch at Rannoch and in the lowland, and the twelve-kind wood at the middle end. No observations. See `experiments/birch_leaf.yaml`.

- **Settings and lists:** `bench_box/arms/candidate.json`, `bench_box/mixing/arran-100m.json`, `tools/humber_fine_box.csv`, `tools/pinewoods/ids.txt`, `tools/pinewoods/setaside.txt`.
- **Results and records:** `checks/results/`, `paper/tables/`, `docs/old-commits.txt`.
- **Synthetic stands:** `experiments/growth_drought.npz` holds paired quiet and drought results from `experiments/growth_drought.py` (commit `467b8e7`, seeds 4–6).
- **Synthetic shocks:** `experiments/growth_shocks.npz` holds browsing, beech removal and quiet runs from `experiments/growth_shocks.py` (commit `313c5bd`, seeds 4–6).
- **Synthetic grouping comparison:** `experiments/response.npz` holds paired runs comparing growth rates grouped by trait or by shock response from `experiments/response_groups.py` (commit `b33e475`, seeds 7–9).
- **Synthetic seed pools:** `experiments/pools.npz` holds quiet, browsing and removal runs from `experiments/seed_pools.py` (commit `40946a0`, seeds 10–12).
- **Synthetic joint groups:** `experiments/joint.npz` holds paired growth and seed runs from `experiments/joint_groups.py` (commit `09bcc6f`, seeds 13–15).
- **Synthetic joint drought:** `experiments/joint_drought.npz` holds paired stock runs from `experiments/joint_drought.py` (commit `10ce291`, seeds 16–21).
- **Synthetic gross growth:** `experiments/joint_gain.npz` holds paired stocks and basal area increments from `experiments/joint_gain.py` (commit `487ccbe`, seeds 23–28).
- **Synthetic pooled functional types:** `experiments/pooled_types.npz` holds paired reduced-taxon (`T = K`) succession, shock recovery, productivity and tile speed runs from `experiments/pooled_types.py` (commit `745f095`, seeds 37–42).
- **Synthetic weather order:** `experiments/weather_order.csv` holds paired stand scores (growth, recruitment and diversity at 500 years) scored by `experiments/weather_order.py` from its own synthetic runs (commit `d1ce5e5`, seeds 1–6).
- **Synthetic oak woods.** `experiments/oak_edge.csv` records paired runs from `experiments/oak_edge.py` at `533b97c` for seeds 1–3. The runs compare storm strength in woods with and without beech and acorn dispersal by birds on open ground beside a wood.
- **Synthetic acorn replay.** `experiments/oak_replay.csv` records the GAP 13 storm comparisons with and without replacement of the acorn crop, seeds 1–3 (`experiments/oak_replay.py` at `944673d`, reduced by `experiments/oak_reduce.py` at `f1eddb5`).
- **Synthetic oak wind trials.** `experiments/oak_wind.csv` records 24 summaries from GAP 13 woods with and without beech, with stronger wind on oak alone or on its neighbours alone. We ran `experiments/oak_edge.py` for seeds 1–3 and summarised years 300 and 600 with `experiments/oak_reduce.py` at `62b107f`. See `experiments/oak_wind.yaml` for the commands.
- **Synthetic oak and jay trials.** `experiments/oak_jays.csv` holds 69 summaries of simulated woods and open ground from `experiments/oak_jays.sh` at `c790e70`, reduced at `0fadf03`. No external data. See `experiments/oak_jays.yaml`.
- **Synthetic directed bird-caching trials.** `experiments/oak_directed.csv` holds 234 summaries of simulated open edges, closed woods and gap woods from `experiments/oak_directed.sh` at `6b33380` (seeds 1–3), reduced by `experiments/oak_reduce.py`. No external data. See `experiments/oak_directed.yaml`.
- **Synthetic oak woods with advancing storm edges.** `experiments/oak_advancing.csv` holds 75 summaries of simulated closed woods and open edges from `experiments/oak_advancing.sh` at `44c9d13` (seeds 1–3), reduced by `experiments/oak_reduce.py`. No external data. See `experiments/oak_advancing.yaml`.
- **Synthetic oak woods with uneven light.** `experiments/light_spots.csv` holds 180 summaries and `experiments/light_spots_steps.csv` 144 counts of stems reaching each size, from simulated woods grown by `experiments/light_spots.sh` (seeds 1–3; the batches and commits are in `experiments/light_spots.yaml`). No external data.
- **Synthetic Highland woods.** `experiments/highland_map.csv` combines the map run (`0a0c127`) and the pine-only growth comparison (`ce5c183`) from `experiments/highland_map.py`. It records trunk area, species shares and stem counts at 400 and 1,000 years for seeds 1–3. See `experiments/highland_map.yaml` for the commands.
- **Synthetic birch growth.** `experiments/highland_birch_only.csv` holds the birch-only runs and repeated controls from `experiments/highland_map.py` at `acfcbaa`, seeds 1–3.
- **Synthetic sown pine.** `experiments/highland_sown.csv` and `experiments/highland_sown_trial.csv` hold the full runs and 50-year pilot from `experiments/highland_map.py` at `8e4927d`, seeds 1–3.
- **Synthetic pine growth recovery.** `experiments/highland_onset_small.csv` records the 50-year CPU pilot from `experiments/highland_map.py` at `bfb1f79`. It compares recovery starting at 10, 13 and 17 cm at a fixed water depth of 20 cm for seeds 1–3. See `pilot_run` in `experiments/highland_onset.yaml` to reproduce it. The matched CPU and GPU pilot in `experiments/highland_onset_trial.csv` and the full synthetic woods in `experiments/highland_onset.csv` use the same driver at `39d6f31`. Use the original high count only for diagnosing slot exhaustion. `experiments/highland_onset_high.csv` repeats that count at double capacity using `00dc656`. See `batch_run` in that record.
- **Synthetic real-peat Highland bog.** `experiments/highland_peat_trial.csv`, `experiments/highland_peat_low.csv` and `experiments/highland_peat_high.csv` hold the 50-year matched CPU/GPU pilot and the 960 full 1,000-year woods (`base_status = 0.1`, 5–35 cm, `wet_slope_guess` 0.1 vs 0.3, `poor_peat_entry` birch 0.5 vs 1.0, `seedling_wet` preset vs `birch`, seeds 1–3) from `experiments/highland_map.py` at `ad6b0bf`. See `experiments/highland_peat.yaml`.
- **Synthetic bog woods.** `experiments/planted_entry.csv` records stem counts, trunk area and species shares after 400 years for 240 woods under the hard and planted entry rules. See `experiments/planted_entry.yaml` for the commands run at `36b9b64` with seeds 1–3.
- **Synthetic birch flood entry.** `experiments/flood_birch.csv` holds paired changes in stem counts, trunk area and species shares after 100 years across 1,824 synthetic riverbank stands comparing split and pooled birch flood entry limits from `experiments/flood_birch.py` at `5bb2f4b` with seeds 1–3. See `experiments/flood_birch.yaml` for the design and commands.
- **Storm felling.** `experiments/storm_pulse.csv` records 135 simulated pine and oak runs from `experiments/storm_pulse.py` at `59d6073` with seeds 1–3. It gives trunk area at 50 and 200 years and stem counts at 200 years. See `experiments/storm_pulse.yaml` for the Breckland weather inputs and replay commands.
- **Storm spread with first root damage.** `experiments/storm_roots.csv` records trunk area and stem counts at 200 years for 36 simulated oak and pine runs from `experiments/storm_roots.py` (32794f1). Each comparison pairs seeds 1–3 across two storm spreads for one, four or nine stands per hectare. See `experiments/storm_roots.yaml` for the weather inputs and replay command.
- **Storm spread with advancing edges.** `experiments/gale_shared.csv` gives year 200 trunk area and stem counts for 36 synthetic pine and oak runs at `91483ee`. Seeds 1–3 pair the two spreads for each subdivision. Inputs and commands are in `experiments/gale_shared.yaml`.
- **Inherited ash tolerance across starting shares.** `experiments/ash_starts.csv` holds year 100 and year 300 summaries from 36 synthetic ash-dieback runs of `experiments/ash_starts.py` at `7660fb7`, reduced by `experiments/ash_starts.py table` at `f2309d7`. Four starting shares (1%, 3%, 5%, 40%) cross three heritabilities (0, 0.2, 0.45) across seeds 1–3. No external data. See `experiments/ash_starts.yaml`.
- **Made-up cases for a test:** `tests/data/browse_cases.npz`, from the author's package wights.

## Values taken into the trait files

`src/weald/taxa/data/*.yaml` gives a source for every value. Two model files lend many values:

- **LPJ-GUESS**, `europe.ins` (the European species file of LPJ-GUESS 3.0, as distributed with EC-Earth3). Mozilla Public License 2.0. 73 values in `british15.yaml`, cited `lpjguess2026europeins`. Smith et al. 2001, Global Ecol. Biogeogr. 10:621; Hickler et al. 2012, Global Ecol. Biogeogr. 21:50.
- **TreeMig**, template species parameters (`TreePars2.txt`, the TreeMig starter kit, https://doi.org/10.16904/envidat.533). CC BY-SA 4.0. Single values cited `treemig2022template`. TreeMig's makers ask that these be cited: Lischke et al. 2006, *Ecological Modelling* 199:409-420; Lischke 2020, *Schweiz. Z. Forstwes.* 171:151-157, https://doi.org/10.3188/szf.2020.0151; Lischke et al. 2026, *Ecography*, https://doi.org/10.1002/ecog.08172.
