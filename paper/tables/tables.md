| table | what | status | source | read | value |
|---|---|---|---|---|---|
| core.model.ENTRY_Z | means of the standard normal's quintiles, where mean-class entries and cohorts are placed | published | standard | none | in the code |
| core.spatial.DENSITIES | radial seed densities per m2 by dispersal kernel | adapted | clark1999seed eq. 8 p. 1478 (2Dt, p = 1); exponential and Gaussian: standard kernels | source | in the code |
| ground.contract.DEFAULT_CLASSES | site classes dry, moist, wet, peat, water and their wetness 0, 0.2, 0.7, 1, 1; water holds no trees | assumed |  | none | in the code |
| ground.landsim.BOGS | landsim wetland codes of raised and blanket bog | published | landsim | source | in the code |
| ground.landsim.FENS | landsim wetland codes of fen, carr, marsh and saltmarsh | published | landsim | source | in the code |
| ground.landsim.DRY_WT | m, summer water table over which the rest of a cell turns from moist to dry | assumed |  | none | in the code |
| processes.ground_layer.MONTH_DAYS | days in each month, February 28.25 | published | standard | none | in the code |
| processes.rates.ADAMS2009 | a, b of Scots pine's dbh increment d (a - b ln d); diagnostics only | published | Adams et al. 2009 eq. 3, Table 1 with no competition | source | in the code |
| processes.rates.CROWNS_MEASURED | m2, adult crown area at d_ref in place of a_adult (Config.crowns_measured) | adapted | pretzsch2014 L1 via huber2019projections ch. 3 Table S4; tallo2022 (Jucker et al., CC-BY 4.0) agrees within a factor of 1.5 for all but birch, elm and yew | secondhand | in the code |
| processes.rates.EXPONENT | exponent of the product of growth factors by combine rule | published | huber2019projections ch. 3 eq. 2 p. 137 and p. 145 (R0, R1); bugmann1996forclim eq. 2 | source | in the code |
| processes.rates.FISH2010_DD | cm/yr, Scots pine dbh increment by dbh class; diagnostics only | published | Fish et al. 2010 Fig. 5 p. 326, read by eye | source | in the code |
| processes.rates.FISH2010_EDGES | cm, the dbh classes of FISH2010_DD | published | Fish et al. 2010 Fig. 5 p. 326, read by eye | source | in the code |
| processes.rates.HUBER_S1 | kHMax1 (m) and the peak dbh increment (cm/yr) its kG1 assumes, by taxon | published | huber2019projections ch. 3 App. S1 Table S1 pp. 176-177 | source | in the code |
| processes.rates.KG_PEAK | cm/yr, optimum peak dbh increment for h_max below / at least KG_TALL | published | huber2019projections ch. 3 p. 136 | source | in the code |
| processes.rates.LIME_P | lime's crop as a share of a full one by LIME_TX | adapted | Pigott & Huntley 1981 (30 degree-hours above 19 C within 3 days), daily spread from HadCET; tools/lime_fertility.py | secondhand | in the code |
| processes.rates.LIME_TX | C, mean daily maximum of the flowering months, the abscissa of LIME_P | adapted | Pigott & Huntley 1981; tools/lime_fertility.py | secondhand | in the code |
| processes.rates.OAK_MEASURED | oak's lc, seed_m2 and disp_m in place of the library's (Config.oak_measured) | adapted | ligot2013 Table 1 (oak's young-seedling light minimum 10 %); worrell1991 (FC Occasional Paper 31, 50-80 acorns/m2 in good years); pons2007 (jays, mean caching distance 68.6 m) | source | in the code |
| processes.rates.RR | coefficients of the chance to die from bark thickness and crown scorched | published | Ryan and Reinhardt as iLand's documentation gives it, via palimpsest models/burnt.py; not read by weald | secondhand | in the code |
| processes.rates.SIZE_MORT | background yearly probability 0.1 (dbh / d_max)^2.3 | published | huber2019projections ch. 3 App. S1 eq. 10 p. 186 | source | in the code |
| processes.rates.SPROUT | share of dying stems that sprout, youngest and oldest sprouting age, years; lime's oldest taken to its max_age (assumed) | adapted | leonardsson2015 (Sweden, 9 years after cutting: hazel 0.95, lime 0.85, beech 0.08, birch 0.08); cantarello2017 Table 1 (New Forest, after Newton 2013), whose 0/1 shares are assumptions | source | in the code |
| processes.rates.STOOL_D | cm, a stool's basal-area-equivalent diameter at which its growth stops (Config.stool_size) | adapted | harmer2004 (FCIN 56) Table 3: neglected hazel stools at Herriard, 157-250 cm2 basal area at 30 cm | source | in the code |
| processes.rates.STORM_H | m, stems shorter than the first height are sheltered, taller than the second fully exposed (storm quine) | assumed |  | none | in the code |
| processes.rates.TOP_HEIGHT_OWN | the yield table each taxon's top height is fitted to, its own h_max held | adapted | hamilton1971forest (FC Booklet 34) Appendix V (elm on beech, alder on SAB) | source | in the code |
| processes.rates.TOP_HEIGHT_STANDIN | taxa with no table of their own: the table whose shape they take and the h_max it is fitted at | assumed |  | none | in the code |
| processes.rates.TOP_HEIGHT_TABLES | top height (m) by age: Scots pine YC 14, oak YC 8, beech YC 10, sycamore-ash-birch YC 12, hazel coppice | published | hamilton1971forest (FC Booklet 34) Tables 58, 70, 71, 72; jeffers1956 (FC Bulletin 27) Table 3 | source | in the code |
| processes.rates.WET_SEASON | months of the growing season the waterlogging scale counts: April to September | published | niinemets2006tolerance waterlogging scale; dister1983 | unread | in the code |
| processes.rates.WL_SCORE_DAYS | days of growing-season saturation by waterlogging score 1-5 | published | niinemets2006tolerance waterlogging scale | unread | in the code |
| processes.rates.YEW_MEASURED | yew's female share, first seed (yr) and peak dbh increment (cm/yr) in place of the library's (Config.yew_measured) | adapted | thomas2010 (synthesis of thomas2003 Biological Flora): UK yews about 45 % female; first viable seed at 30-35 yr in the open; young rings 0.13-2.54 mm a year | source | in the code |
| processes.water.CLAT | Thornthwaite and Mather sunlight correction by month, 45-50 N | published | pastor1985linkages SUBROUTINE MOIST p. 77 | source | in the code |
| processes.water.DD_CORR | degree days above 5.5 C a month's spread adds, by monthly mean | published | bugmann1994ecology eq. 3.72 and Tab. 3.9 | source | in the code |
| processes.water.MONTH_LEN | days in each month | published | standard | none | in the code |
| run.national.FAR_GROUPS | (a m, b) by dispersal mode | published | Bullock et al. 2017 (J. Ecol. 105:6-19): the group fits of the log-sech and exponential-power kernels | source | in the code |
| run.national.FAR_MODE | dispersal mode of each taxon; the rest wind | adapted | Bullock et al. 2017 dispersal modes; jay- and thrush-carried trees in the vertebrate group, a choice | source | in the code |
| run.national.TRAVEL | way of travel of each taxon, which names its far_q; the rest wind | assumed |  | none | in the code |
| processes.rates.STUMP_LEFT | whether a death leaves a live stump that can sprout, by cause (age and cold yes; slow growth, flood and the reset no); assumed: no source read, asked of the librarian | assumed |  | none | in the code |
