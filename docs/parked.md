# Parked

Questions set aside while one chapter is open. Each line: what, where it stood, what it waits on.

- Sprouting (`resprout='stump'`, c04b9f5, off): judged by the cards, not by Breckland.
- Top-height growth (e8cdfea, off): judged with the backbone families on the growth card; its 2 cm cap binds on 61 % of basal area.
- Hazel stool size (`stool_size`, ab98488, off): no effect on 10 mean classes; needs a stem-age series for uncut hazel stools.
- Light ranks (`lc_rule='niinemets_rank'`): unread under kla94/kly94; would need to act on those to mean anything.
- 12 against 40 classes under a made-up browsing pressure on stems under 2 m: before the deer tile is wired.
- Size at age / size plus age mortality: capped size_at_age equals size by construction; age mortality as a second reading.
- Flood rule bench from wold.
- gb3 lime seam (N 455-465 / E 420-520 and E 410), block edges.
- Beech entering along the whole south coast at once (coastal seeding from continental dates).
- Lime falling 16.5 to 5.6 % in the joined run; alder 0 in gb3.
- Unthinned maximum basal area source (Reineke, Pretzsch, no-thin tables, old natural stands) for the structure card.
- Merge feat/hold-forcing; tell palimpsest the "national" preset.
- palimpsest's four public calls (mail f027a7c2): stand heights and stems; full-light growth factor with its cold/dry/wet parts; open-grown height and dbh by year; the size axis per species. Keep steady: Runner.forcing/step/clear/blow/burn/plant, Model.live, Model.observe, RAW by name, water.TM_DTT.
- Insch pine at year 2825 loses 20 % of basal area in 25 years under mortality_size after palimpsest's pin moved to 28d4b57 (palimpsest's note): it is 3c7f894 (mortality_size on). Whether large pine should die that fast is for step 3, scored on the cards.
- Lake District nearly all alder in the joined run (327-337 E, 507-517 N). Not seed alone: elm in the box from 9,300 BP stays at 0.2-0.6 km2 while alder, in from 8,300 BP, takes 26 km2 by 7,000 and pushes out pine and birch; oak arrives only at 4,200 and ash at 5,400. Neither package does it alone (palimpsest). Look first at the moisture the joined run handed the trees on those slopes (mapground held 2, wold 2ffed8c).
- Beech takes 44-50 % of crowns off bog in the Flow Country window (very-poor-flow, 5a8f5dd): seed of every native species was sent there by design, so the question is beech's cold and wet limits. Check with the far-north squares of the Channel-Cairngorms strip; no chapter.
- Wet harm after several years over the limit (agreed with wold-engine and palimpsest-sim, 24 Dec): weald reads each year's own depth, and wet harm waits for persistence, as slow growth waits SLOW_YEARS. WET_HAZARD is from 7 years of ponding (boczon2009). Bench together with wold's MapGround level_years=1; neither goes alone. Wicken 21 to 14 m2/ha was on the ten-year mean.
  For it: Glenz 2006 Fig. 2 (librarian, reports/library/flood-days-trees.csv) gives by species the share of the growing season flooded with no deaths and with some, one long flood each, no yearly rate; check weald's per-taxon flood_lim against it (oak disagrees with itself: 15-17 % in one flood, 65 % without deaths in the other).
- Sprout table against the librarian's stumps-1.md (cut stems, read at source): birch 0.08 (Leonardsson 2015, counted 9 years on) against 73-100 % at 5-24 years (Hytonen 2019, Rydberg 2000), possibly sprout losses weald works out itself counted twice; oak falls with stump size (85 % at 2 cm to 36 % at 80); no support for a youngest age of 10 for every tree (2 cm stems and 5-year stands sprout). Revise before any sprouting default; the 24 Dec strip arm ran the old table.
  Also there, part 4: unfenced hazel stools cut at the ground near Oxford, 53 of 55 dead in 5 years under roe and muntjac, none of 44 cut at 1.2 m: browsing should kill stools, driven by wights' share bitten.
- Bramble and other woody food under 2 m for the deer (asked by palimpsest-sim and orch, 24 Dec). Medium size, mostly data.
  - Already there: the simple ground layer (ground_layer.py, ground4.yaml) steps kg dry a hectare by month and kind, per stand and class, under the year's floor light, with digestibility by month and an ungrazed reference pool (wights' rule). `Model.ground_month` steps one month at a time, so a deer loop can sit between months. palimpsest's joined runs do not turn it on yet.
  - What can stand in now: dwarf_shrub (heather) is woody and evergreen, but only on acid, open ground (kla 9, ellenberg_r 2). Grass and bracken are not browse. None grows under a canopy.
  - New data: a bramble kind, one record of the same 23 traits. To source: yearly growth in full light and in shade (the light response, kla); winter-green leaves (the loss row); digestibility by month; Ellenberg R and N; height and bulk density; arrival. Holly and ivy under 2 m could follow the same way.
  - New code, small: an "eaten" input to ground_month that takes kg from live mass, as `much` now only scales growth, and a row that reports what was there within reach before the bite. Under 2 m is all of a ground kind, so reach needs no rule.
  - Sources to ask the librarian for: bramble biomass and cover against canopy light in British woods, its yearly production, the share deer take, and its winter leaf retention.
- Establishment cap (librarian seeds-to-saplings-1.md): EST_CAP 100 a ha a year may be about 15 times too low on open ground (birch 11,633 a ha at 8 years, Estonia, one plot), about right under trees (1-68 past 1.3 m at four Finnish sites). Lift it only with SEED_HALF raised in the same change.
- Too few stems? weald's Breckland oak wood is lighter than any measured oak wood (17-19 % at hazel's crowns, 21 % floor, 24 % open above 5 m at 9,000 BP, against 8.4 % and 12.8 % gap; sprout-stumps-breckland), and its trees grow too fat too young against Booklet 34. The two may be one fault: too few stems for the size.
- Light by tree (orch, 24 Dec): every taxon's kLy establishment light against the lowest light its seedlings are measured to live in, with growth and death in shade sourced too, changed for all that are off, not hazel alone; say what a shaded hazel's pollen counts for. Forecast hazel, oak, elm and lime at 9,000 and 6,000 BP before the run. Librarian asked for the table.
- Sparse trees on bog (orch, 24 Dec; after light and hazel): with bog as a class of its own no tree stands on it (under 0.1 m2/ha, palimpsest 68d12a1), where real bogs carry thin pine and birch. Wanted: a sourced sparse cover for bog.

## Why oak stands so early on Breckland (first after the national wiring)
At the Breckland meres the tree most over in pollen at 9,500-8,500 BP is oak (+0.38 to +0.51), not pine; hazel would need 33-42 times its crown at 9,000 (palimpsest-sim, pollen_why.py). If hazel held the ground at 9,000 because oak had not come or was thin, the fault is oak's coming, not hazel's shade. A look with no new trees: when oak first seeds the tile, from which side or by seed given everywhere, how fast it fills, whether the cold of 9,500-8,500 touches it. Birks' dates stay out as input and as mark. One mere is one place: before any rule changes for it, get the same made-less-counted table at the other open English sites.
