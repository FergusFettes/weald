| name | value | status | read | source |
|---|---|---|---|---|
| rates.CROP_CUT | 0.5 | published | source | treemigdoc2025 (TreeMigDocu 2023): the crop is a most, halved for good and bad years |
| rates.GROWTH_DEATH_SCALE | 1.0 | fitted | secondhand | as counted; closed-stand-today (25 building reserves' stems and basal area, unthinned pine 56.5, with felled Booklet 34 growth, today's entry, gales before the lam / 2 correction) puts its best at 0.5 to make up for entry's stem cap |
| rates.GROWTH_DEATH_SIZE | 0.0 | fitted | secondhand | fitted: closed-stand-today (with gales before the lam / 2 correction); Hülsmann et al., EnviDat doi:10.16904/envidat.27, counted in adult-death-by-growth-1.md: oak at 0.03-0.1 cm/yr dies at 14, 7.9, 2.7 in 100 at 7-15, 15-30, over 30 cm |
| rates.GROWTH_DEATH_REF | 20.0 | assumed | none | assumed: the table's middle size, about |
| rates.SPOT_KEEP | 0.9389309106617063 | assumed | none | assumed: experiments/dark_floor.yaml: half the light a thinning lets in is gone in 11 years in weald's own mixed wood (10 to over 30 by kind); 0.5 to the 1/11 |
| rates.SPOT_N | 64 | assumed | none | assumed:  |
| rates.SIDE_B | 2.3 | fitted | none | fitted to rays round 14 single openings (experiments/gap_light.py), rms 0.02; flat sideways travel of the season's light by geometry gives 1.9 |
| rates.SIDE_GROUND | 0.4 | assumed | none | assumed: prior: by geometry about 60 % of the stands touching a random 30 m stand lie in its own hectare |
| rates.SIDE_CROWN | 0.5 | assumed | none | assumed: prior: crowns half the tree deep, inside the swap only |
| rates.GB_SCALE | 1.4 | fitted | secondhand | fitted at the range's top: closed-stand-today (felled Booklet 34 growth with woods left alone: 25 building reserves, unthinned pine; with gales before the lam / 2 correction); grzeszkiewicz2022, plaga2023 give 1 |
| rates.GB_FALL | 0.9 | fitted | secondhand | fitted: closed-stand-today (with gales before the lam / 2 correction), within the falls of librarian stand-growth-light-1.md read on h/h_max (pine near 0.6, beech near 1.2, the shared reviewer's sum) |
| rates.GROWTH_DEATH_D | 10.0 | published | secondhand | hulsmann2018mortality via librarian adult-death-by-growth-1.md: the table's trees are from 10 cm |
| rates.GB_SEASON | 0.78 | published | secondhand | wold-maps, store gb-68f4a91 (CHELSA rsds 1981-2010): April-September 15.25 against the year 9.84 MJ/m2/day over Britain's land |
| rates.GB_FORM | 0.5 | assumed | none | assumed:  |
| rates.GB_PAR | 0.5 | published | secondhand | librarian stand-growth-light-1.md (halve for all sunlight) |
| rates.RSDS | 9.84 | published | secondhand | wold-maps, store gb-68f4a91 (CHELSA rsds 1981-2010), yearly mean over Britain's land; 4-6 % over the Met Office's hours of sun |
| rates.LEAF_STEM_OFF | 0.3333333333333333 | assumed | source | assumed: the librarian's give or take a third on such rules (leaf-area-1.md) |
| rates.SCORE_BAND | 1.0 | assumed | source | assumed: one band of the shade score (janse2007 p. 1253 bands, niinemets2006tolerance) |
| rates.K_MAX | 20.0 | assumed | none | assumed: numerical: the curve is near straight by here over 5-50 % light |
| rates.K_STEPS | 4000 | assumed | none | assumed: numerical: grid for the k search |
| rates.SHADE_H5 | 0.18329380294502295 | adapted | source | geometric mean of the three hazards at 5 % in SHADE_DEAD (petritan2007 p. 405); was 0.663 on the ten-year figures read as three-year, mended 1 January 2027 |
| rates.SHADE_S | 0.025010474587566823 | adapted | source | mean over SHADE_DEAD of 0.05 / ln(hazard at 5 % / hazard at 10 %) |
| rates.SHADE_L5 | 0.05 | published | source | petritan2007 p. 405, the lower light given |
| rates.H0 | 1.3 | published | source | huber2019projections ch. 3 Appendix S1 eqs. 1-3 p. 185 (breast height 1.3 m); recruits enter at 1.27 cm dbh (ch. 1 p. 35) |
| rates.LAYER_M | 1.0 | assumed | none | assumed: numerical resolution of the light profile |
| rates.N_LAYERS | 48 | assumed | none | assumed: numerical: layers cover 48 m |
| rates.LAI_CLOSED | 5.0 | assumed | none | assumed: canopy weald and pretzsch only, not the default forclim1994; converts cast into an extinction (0.07-0.6 over the taxa); ForClim uses one extinction, kLAtt 0.25, on leaf area from foliage weight (huber2019projections ch. 1 Table 1 p. 36-37) |
| rates.LAI_CROWN | 3.0 | assumed | none | assumed: canopy weald and pretzsch only, not the default forclim1994; leaf area per m2 of crown; ForClim's leaf area (kC1 kC2 kA1 dbh^kA2, ch. 1 Table 1 p. 36) over weald's crown area gives 1-12 for lime, beech, oak and pine, by light (kA1min to kA1max) |
| rates.ALLOM_S | 1.2 | assumed | none | assumed: ForClim has no static H-D curve: dH = gS (1 - (H-1.3)/(kHMax-1.3)) dDBH with gS = kSMin + kE1 (1 - light), kSMin 1.3 kLa + 39.5, kE1 14 kLa + 13 (huber2019projections ch. 3 App. S1 eqs. 1-5 p. 184), about 0.4-1.9 m/cm; evans2015 (Wytham, Sci. Data) fit this form per taxon, parameters in Dryad data record 7, not obtained |
| rates.X_MAX | 0.9 | assumed | none | assumed: dbh is frozen past this share of h_max to keep the inverted curve finite |
| rates.D_REC | 1.27 | published | source | bugmann1996forclim; huber2019projections ch. 3: recruits enter at 1.27 cm dbh (growth_state diameter only) |
| rates.DD_TOP | 4.0 | assumed | none | assumed: the largest dbh increment, cm/yr, diameter classes' substeps keep under one class a substep; ForClim's peak optimum increments are 1-2 cm/yr (huber2019projections ch. 3 p. 136) |
| rates.ELM_DISEASE_D | 10.0 | assumed | secondhand | assumed: issue 7: big enough for the beetles; Forest Research (Dutch elm disease: central and southern Britain): regrowth is attacked once large enough for beetles to breed in, hedgerow elms of 3 to 12 m died in 1994-5; Harwood et al. 2011 (swarm #25): susceptible at 15 yr with ~20 yr cycles (no DBH given); no count by size found (Greig 1994 pending download in swarm #25). 10 cm is quoted for wych elm in a paper seen only through a search page; under about 20 cm its bark is often smooth and little bred in (Kirby and Fairhurst, Bulletin 60, p. 33) |
| rates.BEECH_COLD_W0 | 1650.0 | assumed | secondhand | assumed: Fish Hill, 270 m, the coolest English mast site in beech-seed-cold-1.md (MASTREE+ V2); warmth from Breckland bench weather (HadUK-Grid, OGL v3) less 240 m at 0.6 C a 100 m |
| rates.BEECH_COLD_STEP | 155.0 | assumed | secondhand | assumed: forclim1994 degree days in 0.6 C on Breckland bench weather 1971-2010; 0.6 C a 100 m from beech-seed-cold-1.md |
| rates.STOOL_LIFE_D | 6.0 | adapted | secondhand | catoni2015 via librarian hazel-in-shade-1.md: five bushes alive at 2.6 % light, 2.15 m tall, 3.1 m3 of crown, so 1.4 to 2.2 m2, at HAZEL_TRUNK_CM2 |
| rates.HAZEL_TRUNK_CM2 | 19.0 | adapted | secondhand | Pajtik 2025 via reviewer hazel-bench-2.md: 34 cm2 of base trunk a m2 of crown over 30 stools, taken to 1.3 m by shape |
| rates.CROWN_CROWDED | 0.45 | adapted | secondhand | Pretzsch 2014 via reviewer crowns-by-kind-1.md: 636 crowded unthinned beech against Tallo's all standings |
| rates.CROWN_FRAC | 0.3333333333333333 | assumed | source | assumed: Thonicke et al. 2010 (Biogeosciences 7:1991-2011) Table 1: crown length 1/3 of height for every woody PFT but tropical raingreen (1/10); no reference given there, so assumed; crown length for fire scorch (Thonicke eq. 17) and crown depth in the gales moment; moves a mid pine at 2000 kW/m from 0.333 (0.25) through 0.420 (1/3) to 0.669 (0.50), experiments/fire_death_source.yaml |
| rates.STORM_START | 30.0 | published | source | Quine et al. 1995, FC Bulletin 114 p. 13: in simple terrain damage is likely above 30 m/s (disturbance storm only) |
| rates.STORM_SPAN | 10.0 | adapted | source | Bulletin 114 p. 13: speeds over 40 m/s can cause widespread damage (storm only); the step from likely to widespread taken as the span of the quadratic |
| rates.STORM_P | 0.05 | assumed | none | assumed: share of exposed stems felled at 40 m/s; checked against Bulletin 114 Table 2.1 (1953, 1968, 1976, 1990), never 1987 |
| rates.STORM_REF50 | 37.8 | adapted | source | Bulletin 114 p. 13: central England 35 m/s at 20 yr, 40 at 100; log-interpolated to 50 yr; interpolated in log return period |
| rates.STORM_LIFT_GUST | 55.0 | adapted | source | FC Bulletin 45 (1968 storm) Table 1: Carron Valley 79 kn computed mean at 05:00; gust/mean 1.4-1.5 (p. 4) (storm_rule lift only); mean times 1.45, with the bulletin's note that computed means ran above measured |
| rates.STORM_LIFT_H50 | 9.55 | fitted | source | FC Bulletin 45 Table 10: share of crop area windthrown by height class, Carron Valley (storm_rule lift only); least squares on the six classes to 12 m, both soils averaged; young planted spruce, area not stems |
| rates.STORM_LIFT_SIGMA | 0.345 | fitted | source | FC Bulletin 45 Table 10 (storm_rule lift only); fitted with STORM_LIFT_H50 |
| rates.CREG_SOIL | {'A': 1.0, 'B': 0.682716049382716, 'C': 0.7777777777777778, 'D': 0.9672839506172839} | adapted | source | nicoll2006anchorage Table 5: Sitka spruce Creg 162.0, 110.6, 126.0, 156.7 N m/kg on soil groups A-D, rooting 40-80 cm (storm_rule lift); Sitka's ratios to group A, used for every species |
| rates.CREG_A | {'pine': 146.4, 'spruce': 162.0} | published | source | nicoll2006anchorage Table 5: Scots pine, soil A, 40-80 cm, 71 trees at 5 sites, SE 9.6 |
| rates.CREG_BROADLEAF | 150.0 | assumed | none | assumed: no broadleaf in nicoll2006anchorage; the range spans its conifers on soil A |
| rates.CREG_REF | 118.3 | adapted | source | nicoll2006anchorage Table 5: Sitka spruce on B and C, 40-80 cm, averaged, for Carron Valley's crop (FC Bulletin 45) |
| rates.VON_KARMAN | 0.4 | published | source | ForestGALES 2.5 manual technical appendix p. 53 |
| rates.AIR | 1.226 | published | none | air density at sea level, 15 C |
| rates.RAUPACH | {'cd1': 7.5, 'cs': 0.003, 'cr': 0.3, 'cw': 2.0, 'lam_max': 0.6} | published | source | ForestGALES 2.5 manual p. 54, after Raupach 1994 (secondhand); fgr gammasolved_fun.R ("corrected by SH Sep 2017") halves lam in cs + cr * lam / 2 |
| rates.SEEDLING_YEARS | {'pine': 8.0, 'birch': 3.0, 'rowan': 3.0, 'oak': 6.0, 'ash': 10.0, 'beech': 11.0, 'willow': 3.0, 'aspen': 3.0, 'alder': 3.0, 'cherry': 3.0, 'crab_apple': 3.0, 'hazel': 6.0, 'elm': 10.0, 'lime': 10.0, 'sycamore': 10.0, 'holly': 11.0, 'hornbeam': 11.0, 'spruce': 8.0, 'juniper': 12.0, 'yew': 12.0} | adapted | source | hagglund1974, aosaar2016, willoughby2007; the lowland end, no judge; pine: Hagglund 1974 self-sown at site index 30; birch read between Aosaar 2016 (6.6 m at 8 yr) and Willoughby 2007 (32 to 306 cm in 5 yr); oak 6 yr seed to 1.3 m in the open (oak-by-age-3.md); ash 10 and beech 11 in openings (Suserup, ash-coming-up-1.md), perhaps slow; GUESSES: rowan, willow, aspen, alder, cherry, crab apple as birch; hazel as oak; elm, lime, sycamore as ash; holly, hornbeam as beech; juniper, yew pine x 1.5; spruce as pine; willow and aspen suckers and stools grow faster, not built |
| rates.SEEDLING_YEARS_HILL | {'pine': 9.0, 'birch': 15.4, 'rowan': 15.4, 'oak': 30.8, 'ash': 51.33, 'beech': 56.47, 'willow': 15.4, 'aspen': 15.4, 'alder': 15.4, 'cherry': 15.4, 'crab_apple': 15.4, 'hazel': 30.8, 'elm': 51.33, 'lime': 51.33, 'sycamore': 51.33, 'holly': 56.47, 'hornbeam': 56.47, 'spruce': 9.0, 'juniper': 13.5, 'yew': 13.5} | adapted | source | holland2021 (FAS page, Kirkton and Auchtertyre), riege2018; birch: about 1 m at 16 yr on poor open ground at 400-600 m (Kirkton, sheep inside some years; Iceland), over weald's R 0.74 at 500 m on Rannoch: 16 x 0.74 x 1.3; rowan as birch, a guess; pine: Hagglund 1974 self-sown at site index 17.3 (Booklet 34 Scots pine YC 4, top height at 100 yr), 12.0 yr, over R 0.75: 9.0; every other kind its lowland years x the like kind's hill over lowland, birch's (15.4 / 3) for broadleaves, pine's (9 / 8) for conifers, a guess; no judge |
| rates.SEEDLING_PACE_PINE | {'hold': (0.25, 0.25, 0.44, 0.62, 0.62, 0.62, 0.62, 0.62, 0.62, 0.62, 0.62, 0.62, 0.62), 'open': (0.25, 0.25, 0.44, 0.62, 0.62, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)} | adapted | secondhand | rao2017 (via wights, figures read by eye); Rao 2017 Mar Lodge, medians of 319 marked wild pines where nothing was bitten, cm a year at a height read off figures by eye by wights (3.5 at 12 cm fenced; 2.2, 2.5, 4.5, 7.6, 6.5, 5.8 at 22-45 cm), over weald's hill pace there (9.9 cm a year, R about 0.69); nothing told past 0.5 m, so two ends |
| rates.SEEDLING_SHADE | {'pine': (0.0, 0.27, 0.36, 0.49, 0.74, 1.0), 'birch': (0.0, 0.17, 0.34, 0.57, 0.86, 1.0)} | published | source | gaudio2011 (pine), wright1998 (paper birch for birch), via sapling-growth-by-light-1.md |
| rates.SEEDLING_SHADE_AS | {'rowan': 'pine', 'beech': 'pine', 'holly': 'pine', 'yew': 'pine', 'hornbeam': 'pine', 'hazel': 'pine', 'elm': 'pine', 'lime': 'pine', 'ash': 'pine', 'sycamore': 'pine', 'spruce': 'pine', 'oak': 'birch', 'willow': 'birch', 'aspen': 'birch', 'alder': 'birch', 'juniper': 'birch', 'cherry': 'birch', 'crab_apple': 'birch'} | assumed | source | assumed: raspe2000; rowan as pine, Raspe 2000: relatively shade tolerant as a seedling; the rest by shade tolerance, a guess: beech, holly, yew, hornbeam, hazel, elm, lime, ash, sycamore, spruce as pine; oak, willow, aspen, alder, juniper, cherry, crab apple as birch |
| rates.PINE_COUNT_YEARS | 4 | assumed | secondhand | assumed: debain2007 via mar_standing; pine_four treats young as a cohort surviving four yearly losses. The abstract says over four years old. Conversion to 1.3 m unknown. |
| rates.SEEDLING_DEATH | 0.1 | assumed | none | assumed: wights browse.SEEDLING_DEATH, a prior; a year for each share of the open pace lost, or to every seedling under count_once standing or pine_four; welch2019 Glen Derry gives at most 0.19 (6 of about 58, 2003-2014) |
| rates.SEEDLING_EDGES | (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3) | assumed | none | assumed: class width, a numerical choice |
| rates.SEEDLING_LIGHTS | (0.0, 0.05, 0.1, 0.2, 0.5, 1.0) | published | source | the light levels of gaudio2011 and wright1998 |
| rates.ROOM_STEMS | 1020.0 | adapted | source | kuehne2013 via young-heights-1.md; the leading trees' height the same from 1,020 to 30,780 planted a ha, unthinned, 24 years; under 1,020 a ha the weight falls linearly to a lone tree's open-grown curve, a guess |
| rates.CROWD_K | 0.14 | adapted | source | kuehne2013 via young-heights-1.md; slope of log thickness of the leading oaks on log room a plant over the eight rings, 0.33 to 9.8 m2; ash gives 0.136 |
| rates.WHITE_OPEN | {'oak': (80, 4.0), 'beech': (70, 5.0), 'ash': (50, 5.0), 'lime': (80, 5.0), 'sycamore': (80, 6.0), 'pine': (70, 5.0)} | published | source | white1998estimating Table 1a p. 4, good site, open grown |
| rates.WHITE_OPEN_AS | 0.62 | assumed | none | assumed: oak's open kG over its Huber kG under split (british15 oak, 209.6 / 338.2), for kinds White leaves out |
| rates.WORRELL | {'elevation': -0.032, 'topex': 0.0332, 'sin': 1.17, 'cos': 0.328, 'hilltop': -1.73, 'elev0': 350.0, 'topex0': 30.0} | published | source | worrell1987predicting App. 2 |
| rates.HEIGHT_BY_YC | {'pine': 0.532, 'birch': 0.359, 'beech': 0.646, 'oak': 0.545} | adapted | source | Booklet 34 via checks/data/bk34_main_crop.csv (SP, SAB, beech, oak); slope of log top height at 60 years on log yield class over the classes printed |
| rates.HEIGHT_BY_YC_AS | 0.359 | assumed | none | assumed: birch's, for kinds the tables leave out |
| rates.ESC_WARM | {'beech': (1200.0, 775.0), 'pine': (975.0, 575.0), 'birch': (975.0, 490.0), 'aspen': (975.0, 685.0), 'oak': (1475.0, 1090.0), 'ash': (1200.0, 775.0), 'elm': (1200.0, 975.0), 'alder': (1200.0, 875.0), 'lime': (1475.0, 1090.0), 'sycamore': (1200.0, 775.0), 'hornbeam': (1475.0, 1090.0), 'cherry': (1200.0, 875.0), 'spruce': (975.0, 375.0)} | adapted | source | pyatt2001esc Fig. 9 p. 28, read off the figure |
| rates.ESC_WIND | {'beech': (14.0, 20.0), 'pine': (14.0, 18.0), 'birch': (14.0, 20.0), 'aspen': (14.0, 18.0), 'oak': (12.0, 18.0), 'ash': (14.0, 18.0), 'elm': (14.0, 18.0), 'alder': (12.0, 18.0), 'lime': (12.0, 16.0), 'sycamore': (14.0, 20.0), 'hornbeam': (14.0, 16.0), 'cherry': (12.0, 18.0), 'spruce': (14.0, 22.0)} | adapted | source | pyatt2001esc Fig. 11 p. 30 |
| rates.ESC_SHARE | (1.0, 0.7142857142857143, 0.2857142857142857) | adapted | source | pyatt2001esc p. 34: yield ratio very suitable 0.75-1, suitable 0.5-0.75, unsuitable under 0.5; each band's middle over very suitable's |
| rates.ESC_HALF | (100.0, 1.0) | assumed | none | assumed: half a column of each figure: how far either side of an edge the slope runs |
| rates.EST_MAX_INTOLERANT | 0.2 | published | source | lpjguess2026europeins, group shade_intolerant est_max |
| rates.PHI_POLY | (0.4999963343143463, -0.041642624884843826, -5.401294765761122e-05, 0.0004025411035399884, -2.719239637372084e-05) | adapted | none | -log((1 - exp(-q)) / q) on q in [0, sqrt(cd1 lambda max)] by least squares on 200,000 points, largest error 2.8e-7 (3.7e-7 in float32); a fit of the exact form, not a source |
| rates.WINTER_DRAG | {'pine': 1.0, 'spruce': 1.0, 'juniper': 1.0, 'holly': 1.0, 'yew': 1.0, 'birch': 0.5, 'rowan': 0.5, 'aspen': 0.5, 'willow': 0.5, 'alder': 0.5, 'oak': 0.5, 'hazel': 0.5, 'ash': 0.5, 'elm': 0.5, 'lime': 0.5, 'beech': 0.5} | assumed | secondhand | assumed: Lai 1955, Aerodynamic crown drag of several broadleaf tree species (CAT10680458), via highland_gales.yaml. Assume all peak gusts in winter and halve pine C on bare crowns from the smallest leaf effect on two trees. |
| rates.DRAG_CN | {'pine': (3.07, 0.75), 'spruce': (2.35, 0.51)} | adapted | source | ForestGALES 2.5 manual p. 54 (Mayhead 1973 et al., secondhand); broadleaves take pine's |
| rates.F_CW | 1.1 | assumed | none | assumed: leaning crown's weight; ForestGALES computes it from Neild and Wood 1999, not given |
| rates.STEM_FORM | 0.45 | assumed | none | assumed: between a cone (0.33) and a paraboloid (0.5) |
| rates.GREEN_DENSITY | 900.0 | published | source | ForestGALES 2.5 manual p. 52: typically 850-1000 kg/m3 |
| rates.EDGE_START | 0.71 | fitted | source | 1987 pine and Carron, experiments/gale_shared.yaml; Fraction of files starting at a gap. |
| rates.EDGE_RESET | 0.84 | fitted | source | 1987 pine and Carron, experiments/gale_shared.yaml; Probability a fall exposes the next tree. |
| rates.EDGE_ROWS | 10 | assumed | none | assumed: Illustrative file length in rows as in experiments/gale_edge.yaml. |
| rates.WOOD_WIND | 0.59 | adapted | secondhand | Oliver and Mayhead 1974, experiments/gale_numbers.yaml; Hourly mean over wood relative to station, extended from one pine wood to all stands. |
| rates.HOUR_PEAK | 1.28 | adapted | secondhand | experiments/gale_numbers.yaml; Scale peak moment from 30 seconds to an hour. |
| rates.PINE_PULL | 3.589 | adapted | secondhand | Peltola 2000, experiments/gale_numbers.yaml; Uprooting moment in N m per m height and squared cm diameter from 44 Finnish pines. |
| rates.PINE_HOLD | 0.72 | assumed | secondhand | assumed: Seipulis 2026, Latvian pine, experiments/gale_numbers.yaml; Range spans first damage to ultimate strength. First damage relative to final moment. Assume repeated loading finishes every damaged pine, extending the ratio from 18–27 m to all heights. |
| rates.PULSE_HEIGHTS | 0.63 | fitted | source | 1987 pine and Carron 1968, experiments/storm_roots.yaml; Pulse length in tree heights fitted with pooled sway and PINE_HOLD. Range tested, not confidence limits. |
| rates.PULSE_PERIOD | 3.6 | fitted | source | 1987 pine and Carron 1968, check 4.5b, experiments/storm_pulse.yaml; Effective seconds for a pulse one height long, assuming the same period at all heights. Sensitivity endpoints, not confidence limits. |
| rates.GALES_SIGMA | 0.25 | adapted | source | nicoll2006anchorage Fig. 3, scatter of single trees about each line, read by eye |
| rates.OPEN_Z0 | 0.03 | assumed | none | assumed: open grassland roughness |
| rates.GUST_MEAN | 1.7 | published | source | FC Bulletin 87 p. 5: ratio of maximum gust to maximum mean hourly wind 1.6-1.8 (1987 storm) |
| rates.GALES_H_MIN | 2.0 | assumed | none | assumed: saplings bend rather than uproot; below it the moment equations lose meaning |
| rates.EST94_P | 0.1 | published | source | bugmann1994ecology Tab. 3.12 kEstP (establishment forclim1994 only) |
| rates.EST94_NR | 0.006 | published | source | bugmann1994ecology Tab. 3.12 kEstNr, saplings per m2 (establishment forclim1994 only) |
| rates.EST94_PATCH | 833.3 | published | source | bugmann1994ecology Tab. 3.12 kPatchSize, m2 (establishment forclim1994 only) |
| rates.CPA_MAX | 400.0 | published | source | huber2019projections ch. 3 Fig. S9 caption p. 189 (canopy pretzsch_l1, pretzsch_l2 only) |
| rates.K_LATT | 0.25 | published | source | huber2019projections ch. 1 Table 1 (kLAtt, on double-sided leaf area; canopy forclim1994, forclim2009) |
| rates.MAX_LAI | 11.98 | published | source | didion2009gaining p. 1094: kLAImax, double-sided LAI from the light compensation point of Abies alba and Fagus sylvatica (canopy forclim2009 only) |
| rates.A_CLGF | 1.3333333333333333 | published | source | didion2009gaining eq. 5 and Fig. 1 (Mitscherlich and von Gadow 1968 pruning data; canopy forclim2009 only) |
| rates.KG_TALL | 30.0 | published | source | huber2019projections ch. 3 p. 136: species reaching about 30 m have about twice the maximum ring width (growth_state diameter only) |
| rates.STRESS_P | 0.368 | published | source | huber2019projections ch. 1 Table 1 p. 39 (kSlowGrP 0.368); bugmann1996forclim p. 2059 and eq. 3: a yearly probability, 1 % survive 10 yr |
| rates.STRESS_HAZARD | 0.4588658848352796 | published | none | -ln(1 - STRESS_P), the hazard whose yearly death probability is STRESS_P |
| rates.STRESS_R | 0.1 | published | source | huber2019projections ch. 3 p. 141 (GRF < 0.1) |
| rates.YOUNG_ENTRY_H | 1.3 | assumed | none | assumed: shared-reviewer 25 Dec: enter at the height the stem is set down, not 0.8 m |
| rates.YOUNG_SLOW_D | 4.0 | assumed | none | assumed: shared-reviewer 25 Dec: where STRESS_P_SAPLING gives way to stress_p |
| rates.SLOW_DD | 0.03 | published | source | huber2019projections ch. 3 p. 141 (0.03 cm/yr); bugmann1996forclim p. 2059 (0.3 mm) |
| rates.SLOW_YEARS | 3 | published | source | huber2019projections ch. 3 p. 141 (at least three consecutive years); bugmann1996forclim p. 2059 says >= 2 yr |
| rates.LIGHT_K | 4.64 | published | source | treemigdoc2025 eq. 43 p. 17 (4.64 in gl1) |
| rates.COLD_HAZARD | 1.0 | assumed | none | assumed: rate of dieback below tcmin_surv; landsim uses 0.1, uncited |
| rates.EST_CAP | 0.01 | assumed | none | assumed: shared recruit cap; ForClim's kEstNr is 0.006 m-2 yr-1 (bugmann1996forclim p. 2058) |
| rates.SEED_HALF | 1.0 | assumed | none | assumed: seed density at which establishment saturates; no source |
| rates.GDD_K | 0.0013 | assumed | none | assumed: TreeMig sets 1.385/Delta75 per species (treemigdoc2025 eq. 44); one value for all taxa here |
| rates.FLOOD_FULL | 60.0 | assumed | none | assumed: no flood-duration source |
| rates.FLOOD_HAZARD | 0.3 | assumed | none | assumed: no flood-duration source |
| rates.WET_DAYS | 30.5 | assumed | none | assumed: prior: a month whose mean water depth is within wet_depth counts in full |
| rates.BROWSE_H | 2.0 | assumed | secondhand | assumed: prior: red deer's reach about 1.8-2 m, roe about 1.2 m (orchestrator's note, secondhand); the ground's browse_h overrides it |
| rates.STRESS_P_SAPLING | 0.3 | adapted | secondhand | dekker2009 Eur J For Res 128:455 Fig. 3 (read through a research agent): 5-yr death A*exp(-B g), A=1, B=1.256 birch, 1.240 Douglas fir, 1.566 larch; at g=0.15 mm/yr 0.30, 0.30, 0.27 a year; Scots pine A=0.378, B=0: 0.09. Every taxon borrows 0.30 |
| rates.SAPLING_D | 4.0 | adapted | secondhand | hulsmann2018 Ecol Appl 28:522 Table 1: Swiss reserves record stems from 4 cm (German 7 cm). From the 25 building reserves of that open data (envidat.27), stems under 0.3 mm/yr die at 0.044/yr at 4-15 cm (0.031-0.056), 0.029 at 15-25, 0.016 at 25-40, 0.009 over 40, all kinds, a third beech (the librarian's count, adult-death-by-growth-1.md). An earlier count over the whole file, the sealed reserves very likely among them, was seen and is replaced; the 4 cm stands by the new one. Data: Hülsmann et al., EnviDat doi:10.16904/envidat.27, ODbL 1.0 (share-alike on the database; credit the authors). Only derived rates are kept here |
| rates.STRESS_P_MEASURED | 0.049 | adapted | secondhand | marano2026 GMD 19:1121 (read through a research agent): ForClim v4.2 overestimates beech mortality by a factor of 7-8 against German ICP Level I plots; 0.368/7.5. Field drought deaths: Lady Park beech 17 % over 1977-92, ICP beech 0.34 %/yr 2018-22, Swiss early-browned beech 2.1 %/yr (frei2022) |
| rates.ROOT_BETA | 0.966 | published | source | jackson1996global Table 1 (Oecologia 108:389): temperate deciduous forest, cumulative root share 1 - beta^(depth cm), r2 0.97; conifers take 0.976 by trait |
| rates.WET_WINTER | 0.25 | assumed | none | assumed: dormant-season flooding harms trees less than growing-season flooding (qualitative; no figure found); wet_rule graded only |
| rates.YOUNG_DRY_S | (0.08, 0.27) | assumed | none | assumed: shared-reviewer 25 Dec: Bavaria mean shortage 2006-17 (ordinary) and 2018-20 (dry), at 170 mm |
| rates.YOUNG_SLOW_YEARS | 5 | published | secondhand | dekker2009 pp. 457-458: last five rings, deaths five years' worth |
| rates.YOUNG_SLOW_PINE | 0.091 | published | secondhand | dekker2009 p. 461: 38 % in five years, no link with growth |
| rates.YOUNG_SLOW_LOW | 0.044 | adapted | secondhand | Hülsmann et al., EnviDat doi:10.16904/envidat.27, 25 building reserves, counted in adult-death-by-growth-1.md: reserve stems 4-15 cm under 0.3 mm a year, 4.4 %; lent to kinds without a count at the kind end |
| rates.WET_CAP | 0.5 | adapted | secondhand | trees-by-water-depth-1.md: best growth at 50-70 cm; shared-reviewer 25 Dec: cut each month before the mean |
| rates.WET_SURFACE_D | 0.04 | adapted | secondhand | huikari1967 via trees-by-water-depth-1.md: Kivalo birch with wells at 4 cm grew 0.53-0.73 of best, no deaths told |
| rates.WET_HAZARD | 0.24 | adapted | source | boczon2009 pp. 323, 326 (Bialowieza alder under beaver ponds 2001-2008: 135 of 167 dead, -ln(0.19)/7); Illinois impoundment near all dead in 6 yr (Yeager 1949, secondhand); the ramp from limit to full stress is a prior |
| rates.WET_RAMP_DAYS | 183.0 | assumed | secondhand | assumed: prior: one slope for every taxon, set so alder (flood_lim 180 d) reaches WET_HAZARD when flooded all year, as boczon2009's beaver-pond alder; frye1992growth: 1-yr seedlings of most of 22 species survive 120 d of standing water, so death past a limit is slow |
| rates.N_K1 | (-0.016, -0.022, -0.016) | published | source | bugmann1994ecology Tab. 3.13 (from Aber et al. 1979, Pastor & Post 1985) |
| rates.N_K2 | (2.245, 30.605, 43.973) | published | source | bugmann1994ecology Tab. 3.13 (from Aber et al. 1979, Pastor & Post 1985) |
| rates.N_AVAIL | 100.0 | published | source | bugmann1994ecology p. 102: 100 kg/ha assumed at all sites |
| rates.KTRMAX | 30000.0 | published | source | huber2019projections ch. 3 App. S1 pp. 179-180 kTrMax (Brang et al. 2015 storm areas, trees >= 0.77 cm dbh); establishment huber2019 only |
| rates.DROUGHT_HALF | 0.75 | adapted | source | drought_form graded only: half where ForClim's sqrt(1 - dr) is half (bugmann1996forclim) |
| rates.TOP_HEIGHT_CAP | 2.0 | adapted | source | huber2019projections ch. 3 p. 136 (the tall group's optimum peak dbh increment), here for every taxon as a cap that binds near h_max under height_growth top_height |
| rates.DROUGHT_N | 4.0 | assumed | secondhand | assumed: drought_form graded only: steepness of a Hill curve, the form of 3-PG's soil-water modifier (Landsberg & Waring 1997, secondhand); value not from a source |
| rates.HUBER_DR | (0.1, 0.5) | published | source | huber2019projections ch. 3 App. S1 p. 180, Fig. S3 (drought cut of kTrMax); establishment huber2019 only |
| rates.HUBER_DD | 1225.0 | adapted | source | huber2019projections ch. 3 App. S1 p. 180, Fig. S3 (degree-day cut of kTrMax; on weald's degree days, not his sum); establishment huber2019 only |
| rates.HUBER_EF_RAMP | {'dr': 0.08, 'wit': 1.0, 'dd': 256.0, 'light': 0.5} | adapted | source | huber2019projections ch. 3 App. S1 p. 181, Fig. S4 (continuous establishment flags); light ramp on the kLy94 floor threshold, dd ramp on weald's degree days |
| rates.BASE_WEIGHT | 0.5 | assumed | none | assumed: landsim wiki/design/soil/README.md:264 (a prior there) |
| rates.BASE_SD | 2.0 | assumed | none | assumed: landsim wiki/design/soil/README.md:264 (a prior there) |
| rates.ASH_BY_LIGHT | 144.0 | adapted | secondhand | librarian ash-waits-1.md: 45 fruits a waiting seedling (20 to 95; tapper1992, gardner1977) times 16/5, the share that rose in a gap (tapper1993, fig. 3); ash fruits for one tree of 1.3 m; run 64 and 304, never the middle alone; deaths while waiting and the five or six years of rising left out; counted only with est_light score, whose bar 0.137 is a guess from the tolerance score, no light was measured |
| rates.VERY_POOR_BASE | 0.12 | adapted | source | wold sources/ground.py: peat 0.1, lowest bedrock 0.15 |
| rates.SOIL_FOOD_CARBONATE | 5.0 | assumed | none | assumed: code of carbonate ground on the soil food scale |
| rates.SOIL_FOOD_M | 0.71 | adapted | secondhand | pyatt2001esc p. 34: 0.625, the middle of suitable, over 0.875, the middle of very suitable |
| rates.ESC_SUITABLE | 0.625 | adapted | source | pyatt2001esc p. 34: suitable 0.5-0.75, the middle |
| model.ENTRY | ('e_seed', 'e_offer', 'e_room', 'e_light', 'e_fit') | assumed | none | assumed: names of the observe_entry columns, counted entry link by link; no number |
| model.ENTRY_SIZES | 5 | assumed | none | assumed: parts an entry splits into in mean classes (bin_move mean) |
| model.ENTRY_OPEN_FLOOR | 0.5 | assumed | none | assumed: floor light below which an entry comes as one cohort |
| model.MERGE_PASSES | 4 | assumed | none | assumed: passes of cohort merging a year |
| water.AWC_PER_M | 150.0 | assumed | none | assumed: loam available water per m; no source read |
| water.TOP_M | 0.3 | assumed | none | assumed: top layer depth; LPJ-GUESS uses 0.5 m |
| water.TOP_DRAW | 0.8 | assumed | none | assumed: monthly draw limit of the top layer |
| water.SUB_DRAW | 0.4 | assumed | none | assumed: monthly draw limit of the subsoil |
| water.TM_CW | 120.0 | published | source | huber2019projections ch. 1 Table 1 p. 39 (kCw 12 cm/month, range 5-20) |
| water.TM_ICPT | 0.3 | published | source | huber2019projections ch. 1 Table 1 p. 39 (kIcpt 0.3, range 0.2-0.4) |
| water.TM_DTT | 5.5 | published | source | huber2019projections ch. 2 p. 90 (k = 5.5 C) |
| water.DD_DAYS | 30.5 | published | source | bugmann1994ecology eq. 3.72 (kDays 30.5 d per month) |
| water.T_SNOW | -1.0 | published | source | huber2019projections ch. 2 eq. 5 p. 89, after McCabe and Wolock 2009 |
| water.T_RAIN | 3.0 | published | source | huber2019projections ch. 2 eq. 5 p. 89, after McCabe and Wolock 2009 |
| water.MELT_ALPHA | 0.5 | adapted | source | huber2019projections ch. 2 eq. 6 p. 90; melt read as min(alpha (T - Tsnow) d, snow) below 5.5 C; eq. 6 prints max(..., 10) |
| water.MELT_OPEN | 3.51 | published | secondhand | Kuusisto 1980, Nordic Hydrology 11(5) 235-242, abstract (secondhand, via wold); mm per degree-day over 0 C in the open |
| water.MELT_SHADE | 1.6 | published | secondhand | Kuusisto 1980 abstract (secondhand, via wold): 0.16 mm less a degree-day per tenth of canopy cover |
| water.DAY_SPREAD | 2.7 | measured | secondhand | wold: sd of daily central England temperature about the monthly mean, Nov-Feb, 1961 on (secondhand) |
| water.CLAT_LAT0 | 45 | published | source | pastor1985linkages p. 77 (table rows 25-50 N; 45-50 carried) |
| water.GROW_T | 5.0 | published | source | lpjguess30 soilwater.cpp (awcont over days above 5 C) |
| synthetic.MONTH_DAYS | 30.4375 | assumed | none | assumed: calendar |
| synthetic.LAPSE | -0.0065 | assumed | none | assumed: standard lapse rate; synthetic ground only |
| synthetic.PET_PER_DEG | 6.5 | assumed | none | assumed: synthetic ground only |
| synthetic.BUCKET_RELEASE | 0.5 | assumed | none | assumed: synthetic ground, v0 one-layer bucket only |
| config.crown_hazel_cm2 | 19.0 | adapted | secondhand | rates.HAZEL_TRUNK_CM2 |
| config.young_p0 | 0.3 | assumed | none | assumed: STRESS_P_SAPLING (dekker2009 Fig. 3) at the darkest living light; arms 0.30 and 0.05 by the reviewer |
| config.vigour_keep | 0.965 | adapted | secondhand | librarian tree-to-tree-1.md: a tree's ten years go with its next ten at 0.7, fading by 0.7 each ten years; 0.7 to the tenth a year, 0.965 |
| config.disturbance_interval | 300.0 | published | source | huber2019projections ch. 3 p. 145: 300-yr average disturbance period for the shifting-mosaic runs (after Schumacher 2004, Janda et al. 2017); none in the old-growth runs; kDistP kills all trees on a patch (p. 139) |
| config.soil_food_under | 0.29 | adapted | secondhand | pyatt2001esc p. 34: the middle of its band under 0.5 over the top band's middle 0.875; low 0, high 0.57 |
| config.very_poor_unsuitable | 0.25 | adapted | source | pyatt2001esc p. 34: unsuitable is a yield ratio under 0.5; low 0, middle 0.25, high 0.5 |
| config.n_bins | 40 | assumed | none | assumed: numerical: classes of the bins representation |
| config.d_top | 200.0 | assumed | none | assumed: cm, top of the shared diameter classes |
| config.h_top | 46.0 | assumed | none | assumed: m, top of the height classes |
| config.slots | 256 | assumed | none | assumed: numerical: tree slots per stand of the individuals representation |
| config.support_m | 150.0 | assumed | none | assumed: m, where the local dispersal kernel is truncated |
| config.wet_depth | 0.3 | assumed | none | assumed: m, water within this depth counts as saturated |
| ground_layer.K_A | 0.6 | assumed | source | assumed: wights standin.py _growth; extinction for the light standing leaf catches; a prior there |
| ground_layer.K_COVER | 0.5 | assumed | none | assumed: cover = 1 - exp(-K_COVER LAI), and shading of lower kinds by taller ones |
| ground_layer.COVER_MIN | 0.05 | assumed | none | assumed: cover below which a kind's height is taken at this cover |
| landsim.START_BP | 11700 | published | source | landsim (year 0 = 11,700 BP); years BP of year 0 |
| landsim.EDGE_SEED | 1.0 | assumed | none | assumed: seeds/m2/yr on a continental edge cell once its taxon's date has come; as seed_rain |
| spatial.BIRD_HOPS | {'jay': (('oak', 'hazel', 'beech'), 200.0, 1200.0), 'rook': (('oak',), 1000.0, 4000.0), 'nutcracker': (('hazel',), 2000.0, 6000.0)} | published | secondhand | librarian far-seed-shares-1.md: jay 1.2 km at most counted (0.2 km inner edge assumed), rook 1-4 km, nutcracker 2-6 km; kinds carried and the span (m) a buried nut lands at |
| spatial.BIRD_SHARE | {'low': 0.01, 'high': 0.1} | assumed | none | assumed: share of the crop carried and buried, low 0.01 and high 0.1, a guess ten times apart |
| national.FOUNDER_SEED | 1.0 | assumed | none | assumed: seeds/m2/yr on a cell for the period after a far founder lands there; as seed_rain |
| national.FAR_LEVELS | ('low', 'middle', 'high') | assumed | none | assumed: weald |
| national.FAR_SHARE_12KM | {'pine': (0.7, 5.0, 30.0), 'birch': (1.0, 15.0, 150.0), 'elm': (0.01, 0.5, 3.0), 'alder': (0.01, 0.3, 3.0), 'lime': (0.005, 0.05, 0.5), 'ash': (0.003, 0.02, 0.3), 'oak': (0.0, 0.01, 1.0), 'hazel': (0.0, 0.01, 1.0), 'beech': (0.0, 0.01, 1.0)} | assumed | secondhand | assumed: librarian far-seed-shares-1.md, corrected 25 Dec 2026: pine adapted from williams2006 fig. 2 (a model of loblolly pine), birch pine times 3, ash from nathan2002; elm, alder, lime, oak, hazel, beech guesses |
| national.FAR_GROUP_12KM | {'wind': 1.13, 'vertebrate': 1160.0} | assumed | none | assumed: bullock2017 group kernels, as the librarian worked them (wind 1.13, vertebrate 1,160 in 100,000) |
| national.FAR_SEEDS_YOUNG | {'pine': 600.0, 'birch': 900.0, 'alder': 900.0, 'oak': 200.0, 'hazel': 1000.0, 'beech': 300.0, 'elm': 1100.0, 'lime': 1100.0, 'ash': 1100.0} | assumed | secondhand | assumed: librarian seeds-to-young-tree-1.md and seeds-beech-hazel-1.md (pine, birch, oak, hazel, beech); alder as birch; elm, lime and ash a hole (ash 55 withdrawn, tapper1992), 1,100 assumed |
| national.FOUNDER_H | 1.3 | assumed | none | assumed: the young tree of 1.3 m that rates.SEEDS_PER_TREE counts; height (m) of the one stem a far founder plants |
| runner.COLD_MEAN_YEARS | 20 | published | source | lpjguess30 vegdynam.cpp establish() and survive(): mtemp_min20 |
| runner.CLOSED_COVER | 0.5 | assumed | none | assumed: crown cover over which a starting stand counts as a closed wood and warns under bins; a guard, not a rule |
| runner.SLOT_FLOOR | 128 | assumed | none | assumed: numerical: smallest slot count a fitted single-tree run starts from when halving cfg.slots; exactness guard redoes any chunk that hits the cap |
| synthetic_ground.t_mean | 9.0 | assumed | none | assumed: C, a designed site's mean temperature |
| synthetic_ground.t_amp | 6.0 | assumed | none | assumed: C, a designed site's seasonal amplitude |
| synthetic_ground.precip | 800.0 | assumed | none | assumed: mm/yr, a designed site's rain |
| synthetic_ground.lat | 52.0 | assumed | none | assumed: degrees north, for Thornthwaite day length |
| landsim_ground.lat | 54.0 | assumed | none | assumed: degrees north, for Thornthwaite day length |
