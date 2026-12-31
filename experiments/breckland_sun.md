# Sun on the Breckland box (building, #37)

**Pine and birch here rest on a borrowed number.** Birch is lent beech's drought slope. On oak's, birch
holds 45 and 37 % of trunk at year 200 (low and high), not 16 and 7: read [GAP 21](../paper/gaps.md) first.

Before the run I expect beech to lose trunk share on sun ground. Its hard
line stops growth at a shortage of 0.37 against 0.53. Compare beech, oak
and pine at 200 years. Call a shift clear of seed variation here if all
three paired differences have the same sign and the smallest absolute
difference exceeds the release range across seeds at that young end.
Report both ends separately. This compares whole evaporation treatments.
Sun alone keeps release drainage. Integration also doubles the slope.
No observed woodland enters this comparison.

## Reproducing the comparison

Use weald ff5bb46 with wold 7ce75db and JAX 0.12.2. With wold installed,
run the following from weald.

```sh
for end in low high; do
  slots=3072
  if [ "$end" = high ]; then slots=6144; fi
  python experiments/lake_district_sun.py --site breckland --wold-data DATA \
    --grow-peat --bog thin --slots "$slots" --young "$end" --seeds 1,2,3 \
    --profiles release,sun_only,integration --years 200 --out "$end.jsonl"
done
cat low.jsonl high.jsonl > breck.jsonl
python experiments/lake_peat.py breck.jsonl
```

The 100 one-kilometre squares start at 582000 E, 278000 N (wold
fine_cuts). They lie at 13–46 m. For these southern lowlands wold
pan_nation.streams takes the river distances in out/in.npz directly.
Use the same grown fifths, zero peat washing, paired storms, four-year
weather draws, wrapped edges and seed input as lake_peat.yaml. Start bare
without people or deer. Keep the Lake exposure approximation in every
arm, including the northern upland Worrell zone as a prior. This
isolates the treatment comparison but cannot establish local heights.

DATA contains the natural store, out/in.npz and recorded river lines.
SHA-256 prefixes for the inputs are 5ad4ea01b5fa1a30 (open manifest),
82186b8e940f690d (national inputs), 42889e6ad168cac7 (river lines) and
98eba03ee25a39e5 (TerraClimate cache at 52.413 N, 0.748 E, using
1971–2010). Each arm grows peat once. The three seeds vary tree events
and weather conditional on that history. Shares use total trunk area
on land that can grow trees. The beech limit counts the fraction of
land-years when the annual water index alone would prevent beech
growth, whether beech stood there or not.

## At year 200

Pine gained more than the release seed range at both young ends. Most
of its gain matched a loss of birch. Beech fell in all six pairs, clearing
the range only at the high end. Oak cleared it at neither end. These are
descriptive comparisons with three seeds on one box.

All 9,941.5 ha of tree ground were off bog. Sun alone and integration
gave the same recorded tree summaries at 50, 100 and 200 years. Below,
the three differences are integration less release in seed order.
Species entries are percentage points of trunk area. See
[the 18 runs](breckland_sun.jsonl) for all 15 kinds and the ground
diagnostics. Run the reader above on that file for every paired change.

| Young end | Measure | Release mean | Release range width | Seed 1 | Seed 2 | Seed 3 |
|---|---|---:|---:|---:|---:|---:|
| Low | Pine | 58.33 | 1.14 | +10.35 | +9.28 | +9.03 |
| Low | Beech | 2.83 | 0.52 | −0.67 | −0.46 | −0.44 |
| Low | Oak | 0.57 | 0.36 | +0.33 | +0.06 | +0.33 |
| Low | Stems/ha | 2667.5 | 51.4 | +48.8 | +81.1 | +21.0 |
| Low | Trunk m²/ha | 62.550 | 0.287 | +0.239 | −0.316 | −0.154 |
| High | Pine | 77.00 | 2.02 | +5.61 | +6.01 | +5.41 |
| High | Beech | 1.63 | 0.17 | −0.58 | −0.61 | −0.64 |
| High | Oak | 0.06 | 0.12 | +0.01 | +0.04 | +0.01 |
| High | Stems/ha | 5226.2 | 518.1 | +295.3 | +355.6 | +220.8 |
| High | Trunk m²/ha | 65.863 | 0.810 | −1.080 | −1.071 | −0.770 |

Mean annual potential evaporation rose from 638.2 to 652.8 mm.
The share of land-years reaching the beech cutoff rose from 0.33% to
5.33% at low (+4.62, +5.14, +5.27 points) and 0.37% to 5.64% at high
(+4.77, +5.25, +5.79). The index and all carried slopes changed together.
This cannot isolate the beech slope or validate any of the slopes.

## Checks and cost

The five-year CUDA trial at high, seed 1, gave 8,603 versus 7,770
seedlings/ha and reached the beech cutoff on 0% versus 16% of land-years.
Both crossed names failed. All 500 terrain parts stayed below the bog
threshold in every arm. In the first batch high seed 2 filled all 3,072
slots in each arm. Keep [the first high runs](breckland_capped.jsonl)
for diagnosis only. Repeating all nine at high raised the observed peak
to 3,322 of 6,144. Low peaked at 1,154 of 3,072. Peaks are read every
five years, so a shorter excursion between readings could be missed.

Cost on one RTX 4060 Ti was 183 s for the trial including installation,
736 s for the 18 runs (8,300 MB peak) and 502 s for the nine repeats
(6,463 MB peak), about 24 GPU minutes reserved in total.
